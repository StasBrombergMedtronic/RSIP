from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cupy as cp
import cupyx.scipy.ndimage as cndi
import nibabel as nib
import numpy as np
import torch

from rsip.src.data import PRED_SEG_INDICES, PRED_SEG_PROBS, FILENAME
from rsip.src.utils.label_utils import get_label_index_from_fnames
from rsip.src.utils.volumes.mask_ops import spacing_from_affine, to_one_hot, remove_small_ccs_cp

from .typings import PipelineSample


class SegmentationPostProcessor:
    """Post-processes raw network segmentation predictions.

    This class encapsulates the logic for refining multi-class segmentation
    predictions by applying anatomical constraints, morphological operations,
    and connected component filtering. The processing pipeline:

    1. Extracts and refines lung mask (1-2 largest central components)
    2. Computes lung convex hull as anatomical boundary
    3. Filters vessels, airways, and lesions using hull overlap
    4. Applies tubularity/branching filters to tubular structures
    5. Reassembles mutually exclusive label map with corrected probabilities

    Attributes:
        sample: Pipeline container with predicted logits/labels and metadata.
        segmentation_fnames: Human-readable class names aligned with logits.
        split_lesions_to_ccs: Whether to relabel lesion voxels by component.
        pred: CuPy array of predicted class indices.
        one_hot: One-hot encoded predictions (num_classes, z, y, x).
        processed_one_hot: Post-processed one-hot predictions.
        spacing: Physical voxel spacing (z, y, x) in mm.
        lungs_label: Index of lung class in predictions.
        vessels_label: Index of vessel class in predictions.
        airways_label: Index of airway class in predictions.
        lesions_label: Index of lesion class in predictions.
    """

    def __init__(
            self,
            sample: PipelineSample,
            segmentation_fnames: Sequence[str],
            split_lesions_to_ccs: bool,
            binary_mode: bool = False):
        """Initialize post-processor with sample data and configuration.

        Args:
            sample: Pipeline container with predicted logits/labels.
            segmentation_fnames: Human readable class names aligned with logits.
            split_lesions_to_ccs: Whether to relabel lesion voxels by component.
            binary_mode: Whether model uses sigmoid activation (True) or softmax (False).
        """
        self.sample = sample
        self.segmentation_fnames = segmentation_fnames
        self.split_lesions_to_ccs = split_lesions_to_ccs
        self.binary_mode = binary_mode

        # Move predicted labels to CuPy for GPU morphological operations.
        self.pred = _torch_to_cupy(sample.volumes[PRED_SEG_INDICES])[0]
        if self.binary_mode:
            # Binary mode provides foreground only; treat background as implicit.
            self.has_background = False
            self.one_hot = (self.pred > 0).astype(cp.uint8)[None, ...]
        else:
            self.has_background = True
            num_labels = int(cp.max(self.pred).get()) + 1
            self.one_hot = to_one_hot(self.pred, num_labels)
        self.processed_one_hot = cp.zeros_like(self.one_hot)

        self.spacing = spacing_from_affine(sample.affine)

        # Extract label indices for each anatomical structure.
        label_offset = 1 if self.has_background else 0
        self.lungs_label = get_label_index_from_fnames(segmentation_fnames, 'lung', background_offset=label_offset)
        self.vessels_label = get_label_index_from_fnames(segmentation_fnames, 'vessel', background_offset=label_offset)
        self.airways_label = get_label_index_from_fnames(segmentation_fnames, 'airway', background_offset=label_offset)
        self.lesions_label = get_label_index_from_fnames(segmentation_fnames, 'lesion', background_offset=label_offset)

    def process(self) -> PipelineSample:
        """Execute full post-processing pipeline.

        Returns:
            The same sample with refined PRED_SEG_INDICES and probabilities.
        """
        # Step 1: Extract and refine lung mask, compute convex hull.
        lung_hull = self._extract_lung_mask()

        # Step 2: Process each anatomical structure using lung hull as reference.
        lesion_ccs = self._process_anatomical_structures(lung_hull)

        # Step 3: Finalize segmentation and update sample.
        self._finalize_segmentation(lesion_ccs)

        return self.sample

    def _extract_lung_mask(self) -> cp.ndarray:
        """Extract refined lung mask and dilate it.

        Returns:
            Binary CuPy mask of dilated lung for filtering other structures.
        """
        if self.lungs_label is not None:
            lung_mask = self.one_hot[self.lungs_label].astype(bool)
            final_lung_mask = self._get_largest_central_lung_ccs(lung_mask, max_components=2)
            self.processed_one_hot[self.lungs_label] = final_lung_mask.astype(cp.uint8)

            # Dilate the lung mask for filtering other structures.
            return _dilate_lung_mask(final_lung_mask)
        else:
            # Fallback: try to load lung segmentation from nifti file.
            return self._load_fallback_lung_hull()

    def _load_fallback_lung_hull(self) -> cp.ndarray:
        """Load lung segmentation from nifti file if available.

        Returns:
            Binary CuPy mask of dilated lung, or full volume if unavailable.
        """
        ct_path = self.sample.volumes.get(FILENAME) or self.sample.volumes.get('filename')
        if ct_path is not None:
            lung_seg_path = Path(ct_path).parent / 'lung_tissue_seg.nii.gz'
            if lung_seg_path.exists():
                try:
                    lung_seg_nib = nib.load(lung_seg_path)
                    lung_seg_np = np.asanyarray(lung_seg_nib.dataobj, dtype=bool)
                    lung_seg_cp = cp.asarray(lung_seg_np)
                    return _dilate_lung_mask(lung_seg_cp)
                except Exception:
                    pass

        # Final fallback: use full volume.
        return cp.ones(self.pred.shape, dtype=bool)

    def _process_anatomical_structures(self, lung_hull: cp.ndarray) -> cp.ndarray | None:
        """Process all anatomical structures (vessels, airways, lesions).

        Args:
            lung_hull: Binary CuPy mask of lung convex hull for filtering.

        Returns:
            Lesion connected components if split_lesions_to_ccs is True, else None.
        """
        lesion_ccs = None
        num_labels = self.one_hot.shape[0]

        for label_idx in range(num_labels):
            if self.lungs_label is not None and label_idx == self.lungs_label:
                # Already processed in _extract_lung_mask.
                continue
            elif self.vessels_label is not None and label_idx == self.vessels_label:
                self.processed_one_hot[label_idx] = self._process_vessels(lung_hull)
            elif self.airways_label is not None and label_idx == self.airways_label:
                self.processed_one_hot[label_idx] = self._process_airways(lung_hull)
            elif self.lesions_label is not None and label_idx == self.lesions_label:
                lesion_ccs = self._process_lesions(lung_hull)
            else:
                self.processed_one_hot[label_idx] = self.one_hot[label_idx]

        return lesion_ccs

    def _process_vessels(self, lung_hull: cp.ndarray) -> cp.ndarray:
        """Filter and refine vessel segmentation.

        Args:
            lung_hull: Binary CuPy mask of lung convex hull.

        Returns:
            Refined vessel mask.
        """
        filtered_vessels = _filter_ccs_by_overlap(self.one_hot[self.vessels_label], lung_hull)
        return _filter_tubular_branchy_ccs(
            filtered_vessels,
            spacing=self.spacing,
            min_size=10,
            tubular_thresh=0.9,
            branchy_thresh=0.9)

    def _process_airways(self, lung_hull: cp.ndarray) -> cp.ndarray:
        """Filter and refine airway segmentation.

        Args:
            lung_hull: Binary CuPy mask of lung convex hull.

        Returns:
            Refined airway mask.
        """
        filtered_airways = _filter_ccs_by_overlap(self.one_hot[self.airways_label], lung_hull)
        return _filter_tubular_branchy_ccs(
            filtered_airways,
            spacing=self.spacing,
            min_size=10,
            tubular_thresh=0.9,
            branchy_thresh=0.9)

    def _process_lesions(self, lung_hull: cp.ndarray) -> cp.ndarray | None:
        """Filter and refine lesion segmentation.

        Args:
            lung_hull: Binary CuPy mask of lung convex hull.

        Returns:
            Lesion connected components if split_lesions_to_ccs is True, else None.
        """
        filtered_lesions = _filter_ccs_by_overlap(self.one_hot[self.lesions_label], lung_hull)
        # Remove small lesion components (keep only > 2 voxels).
        filtered_lesions = remove_small_ccs_cp(filtered_lesions, min_voxels=3, connectivity=1)
        self.processed_one_hot[self.lesions_label] = filtered_lesions

        if self.split_lesions_to_ccs:
            structure = cndi.generate_binary_structure(3, 1)
            lesion_ccs, _ = cndi.label(self.processed_one_hot[self.lesions_label] > 0, structure=structure)
            return lesion_ccs
        return None

    def _finalize_segmentation(self, lesion_ccs: cp.ndarray | None):
        """Reassemble final segmentation and update sample.

        Args:
            lesion_ccs: Lesion connected components if split_lesions_to_ccs is True.
        """
        if self.has_background and self.processed_one_hot.shape[0] > 1:
            # Ensure class 0 stays background wherever no other label occupies a voxel.
            self.processed_one_hot[0] = (cp.sum(self.processed_one_hot[1:], axis=0) == 0).astype(cp.uint8)
            final_pred = cp.argmax(self.processed_one_hot, axis=0)
        else:
            final_pred = self.processed_one_hot[0].astype(cp.uint8)

        if self.split_lesions_to_ccs and lesion_ccs is not None and self.lesions_label is not None:
            lesions_seg = self.processed_one_hot[self.lesions_label] > 0
            final_pred[lesions_seg] = lesion_ccs[lesions_seg] + self.lesions_label - 1

        device = self.sample.volumes[PRED_SEG_INDICES].device
        self.sample.volumes[PRED_SEG_INDICES] = _cupy_to_torch(final_pred, device=device).unsqueeze(0)

        # For sigmoid models (binary_mode=True), keep raw probabilities unchanged.
        # For softmax models, adjust background probabilities to match new segmentation.
        if not self.binary_mode:
            probs = self.sample.volumes[PRED_SEG_PROBS]
            bg_mask = (self.sample.volumes[PRED_SEG_INDICES] == 0)
            bg_mask = bg_mask.expand_as(probs)

            # Softmax model: set background class probability to 1.0 where segmentation is 0
            bg_probs = torch.zeros_like(probs)
            bg_probs[0] = 1.0
            self.sample.volumes[PRED_SEG_PROBS] = torch.where(bg_mask, bg_probs, probs)

    def _get_largest_central_lung_ccs(
            self,
            mask: cp.ndarray,
            max_components: int = 2,
            min_voxels: int = 1e6,
            axial_boundary_margin: int = 10) -> cp.ndarray:
        """Extract the 1-2 largest, most central connected components as lung mask.

        This handles the typical case of two separate lung lobes, or a single
        connected component when lungs are bridged (e.g., near trachea).

        The filtering pipeline:
            1. Filter by minimum size.
            2. Remove CCs that touch or are too close to axial (y-x) boundaries.
            3. Return up to max_components most central remaining CCs.

        Args:
            mask: Binary CuPy mask of the lung prediction.
            max_components: Maximum number of components to keep (typically 2).
            min_voxels: Minimum voxels for a component to be considered a lung.
            axial_boundary_margin: Minimum distance (in voxels) from the axial
                (y and x) boundaries. CCs with any voxel within this margin are
                excluded.

        Returns:
            Binary CuPy mask containing only the selected lung component(s).
        """
        structure = cndi.generate_binary_structure(3, 1)
        labeled, num_features = cndi.label(mask.astype(bool), structure=structure)

        if num_features == 0:
            return cp.zeros_like(mask, dtype=bool)

        component_sizes = cp.bincount(labeled.ravel(), minlength=num_features + 1)[1:]
        component_indices = cp.arange(1, num_features + 1, dtype=labeled.dtype)

        # Step 1: Filter components by minimum size.
        size_valid_mask = component_sizes >= min_voxels
        valid_indices = component_indices[size_valid_mask]
        valid_sizes = component_sizes[size_valid_mask]

        if valid_indices.size == 0:
            # Fallback: take the single largest component regardless of size.
            largest_idx = int(cp.argmax(component_sizes).item()) + 1
            return labeled == largest_idx

        # Step 2: Filter out CCs that touch or are too close to axial boundaries.
        shape_z, shape_y, shape_x = mask.shape
        filtered_indices = []
        filtered_sizes = []

        for idx, size in zip(valid_indices.tolist(), valid_sizes.tolist()):
            coords = cp.argwhere(labeled == idx)
            if coords.size == 0:
                continue

            y_min = int(cp.min(coords[:, 1]).item())
            y_max = int(cp.max(coords[:, 1]).item()) + 1
            x_min = int(cp.min(coords[:, 2]).item())
            x_max = int(cp.max(coords[:, 2]).item()) + 1

            touches_boundary = (
                y_min < axial_boundary_margin
                or y_max > shape_y - axial_boundary_margin
                or x_min < axial_boundary_margin
                or x_max > shape_x - axial_boundary_margin
            )

            if not touches_boundary:
                filtered_indices.append(idx)
                filtered_sizes.append(size)

        # If all CCs touch boundaries, fall back to size-filtered candidates.
        if not filtered_indices:
            filtered_indices = valid_indices.tolist()
            filtered_sizes = valid_sizes.tolist()

        # Step 3: Select most central components.
        volume_center = cp.asarray([shape_z / 2.0, shape_y / 2.0, shape_x / 2.0], dtype=cp.float32)
        centroid_distances = []
        for idx in filtered_indices:
            coords = cp.argwhere(labeled == idx).astype(cp.float32)
            centroid = cp.mean(coords, axis=0)
            distance = cp.linalg.norm(centroid - volume_center)
            centroid_distances.append(float(distance.item()))

        order = cp.argsort(cp.asarray(centroid_distances, dtype=cp.float32))[:max_components]
        order_list = order.tolist()
        selected = cp.asarray([filtered_indices[i] for i in order_list], dtype=labeled.dtype)

        return cp.isin(labeled, selected)


def post_process_segmentation(
        sample: PipelineSample,
        segmentation_fnames: Sequence[str],
        split_lesions_to_ccs: bool,
        binary_mode: bool = False) -> PipelineSample:
    """Post-process raw network predictions using only the predicted segmentation.

    This is a convenience wrapper around SegmentationPostProcessor class.

    Args:
        sample: Pipeline container with predicted logits/labels.
        segmentation_fnames: Human readable class names aligned with logits.
        split_lesions_to_ccs: Whether to relabel lesion voxels by component.
        binary_mode: Whether model uses sigmoid activation (True) or softmax (False).

    Returns:
        The same `sample` with refined `PRED_SEG_INDICES` and probabilities.
    """
    processor = SegmentationPostProcessor(sample, segmentation_fnames, split_lesions_to_ccs, binary_mode)
    return processor.process()


def _filter_ccs_by_overlap(
        mask: cp.ndarray,
        reference_mask: cp.ndarray,
        connectivity: int = 1) -> cp.ndarray:
    """Keep only connected components that have any overlap with a reference mask.

    Uses GPU-based labeling to avoid CPU transfers where possible.

    Args:
        mask: Binary CuPy mask to filter.
        reference_mask: Binary CuPy mask defining the region of interest.
        connectivity: Connectivity for labeling (1=6-connected, 2=18, 3=26).

    Returns:
        Binary CuPy mask with only overlapping components retained.
    """
    # Stay on GPU using CuPy's labeling.
    structure = cndi.generate_binary_structure(3, connectivity)
    labeled, num_features = cndi.label(mask.astype(bool), structure=structure)

    if num_features == 0:
        return cp.zeros_like(mask, dtype=bool)

    # Find which labels overlap with the reference mask (on GPU).
    overlapping_labels = cp.unique(labeled[reference_mask.astype(bool)])
    overlapping_labels = overlapping_labels[overlapping_labels != 0]

    if overlapping_labels.size == 0:
        return cp.zeros_like(mask, dtype=bool)

    # Build mask of overlapping components using GPU isin.
    result = cp.isin(labeled, overlapping_labels)
    return result


def _dilate_lung_mask(
        mask: cp.ndarray,
        iterations: int = 3) -> cp.ndarray:
    """Dilate lung mask using binary dilation.

    Args:
        mask: Binary CuPy mask of the lung.
        iterations: Number of dilation iterations (default: 5).

    Returns:
        Binary CuPy mask of the dilated lung.
    """
    structure = cndi.generate_binary_structure(3, 1)
    dilated = mask.astype(bool)
    # cupyx binary_dilation only supports brute_force for iterations>1.
    for _ in range(max(iterations, 0)):
        dilated = cndi.binary_dilation(dilated, structure=structure, iterations=1)
    return dilated.astype(bool)


def _filter_tubular_branchy_ccs(
        mask: cp.ndarray,
        spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
        min_size: int = 20,
        eps: float = 1e-12,
        tubular_thresh: float = 0.6,
        branchy_thresh: float = 0.2) -> cp.ndarray:
    """Filter CCs using GPU-only shape heuristics.

    A component is kept if either:
        - It is sufficiently tubular based on PCA linearity.
        - It is sufficiently branchy/non-compact based on bbox fill ratio.
    """
    structure = cndi.generate_binary_structure(3, 1)
    lbl, num_features = cndi.label(mask.astype(bool), structure=structure)

    if num_features == 0:
        return cp.zeros_like(mask, dtype=bool)

    sizes = cp.bincount(lbl.ravel(), minlength=num_features + 1)
    candidate_labels = cp.where(sizes[1:] >= min_size)[0] + 1

    if candidate_labels.size == 0:
        return cp.zeros_like(mask, dtype=bool)

    sz, sy, sx = spacing
    keep_labels = []

    for label_id in candidate_labels.tolist():
        coords = cp.argwhere(lbl == label_id)
        if coords.shape[0] < min_size:
            continue

        phys = cp.empty((coords.shape[0], 3), dtype=cp.float32)
        phys[:, 0] = coords[:, 2].astype(cp.float32) * float(sx)
        phys[:, 1] = coords[:, 1].astype(cp.float32) * float(sy)
        phys[:, 2] = coords[:, 0].astype(cp.float32) * float(sz)
        centered = phys - cp.mean(phys, axis=0, keepdims=True)

        cov = centered.T @ centered / max(int(coords.shape[0]) - 1, 1)
        eig = cp.sort(cp.real(cp.linalg.eigvalsh(cov)))[::-1]

        eig1 = eig[0] + eps
        eig2 = eig[1] + eps
        linearity = (eig1 - eig2) / eig1

        if float(linearity.item()) > tubular_thresh:
            keep_labels.append(label_id)
            continue

        mins = cp.min(coords, axis=0)
        maxs = cp.max(coords, axis=0)
        dz = float((maxs[0] - mins[0] + 1).item()) * float(sz)
        dy = float((maxs[1] - mins[1] + 1).item()) * float(sy)
        dx = float((maxs[2] - mins[2] + 1).item()) * float(sx)

        bbox_vol = max(dx * dy * dz, eps)
        voxel_vol = float(sx) * float(sy) * float(sz)
        comp_vol = float(coords.shape[0]) * voxel_vol
        fill_ratio = comp_vol / bbox_vol
        non_compactness = float(cp.clip(cp.asarray(1.0 - fill_ratio), 0.0, 1.0).item())

        if non_compactness > branchy_thresh:
            keep_labels.append(label_id)

    if not keep_labels:
        return cp.zeros_like(mask, dtype=bool)

    keep_labels_cp = cp.asarray(keep_labels, dtype=lbl.dtype)
    return cp.isin(lbl, keep_labels_cp)


def _torch_to_cupy(tensor: torch.Tensor) -> cp.ndarray:
    """Convert torch tensor to CuPy with DLPack when possible."""
    tensor_detached = tensor.detach()
    if tensor_detached.device.type == 'cuda':
        return cp.from_dlpack(torch.utils.dlpack.to_dlpack(tensor_detached.contiguous()))
    return cp.asarray(tensor_detached.cpu().numpy())


def _cupy_to_torch(array: cp.ndarray, device: torch.device) -> torch.Tensor:
    """Convert CuPy array to torch tensor with DLPack when possible."""
    if device.type == 'cuda':
        tensor = torch.utils.dlpack.from_dlpack(array.toDlpack())
        return tensor.to(device)
    return torch.from_numpy(cp.asnumpy(array)).to(device)
