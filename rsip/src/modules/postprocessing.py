from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence, Union

import cupy as cp
import cupyx.scipy.ndimage as cndi
import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
import torch

from rsip.src.data import IMG, PRED_SEG_INDICES, PRED_SEG_PROBS, FILENAME
from rsip.src.utils.label_utils import get_label_index_from_fnames
from rsip.src.utils.volumes.lesion_filtering import keep_lesion_component, measure_lesion_component
from rsip.src.utils.volumes.mask_ops import create_filled_lung_mask, spacing_from_affine

from .postprocessing_vessels import VesselCCReconnectConfig, reduce_and_reconnect_vessel_mask
from .typings import PipelineSample


_LUNG_FILL_CLOSING_RADIUS = 8


class SegmentationPostProcessor:
    """Post-processes raw network segmentation predictions.

    This class encapsulates the logic for refining multi-class segmentation
    predictions by applying anatomical constraints, morphological operations,
    and connected component filtering. The processing pipeline:

    1. Extracts and refines lung mask (1-2 largest central components)
    2. Refines and dilates the lung mask as an anatomical boundary
    3. Filters vessels, airways, and lesions using lung-mask overlap
    4. Applies tubularity/branching filters to tubular structures
    5. Applies final vessel CC reduction and CT-gated gap reconnection
    6. Reassembles mutually exclusive label map with corrected probabilities

    Attributes:
        sample: Pipeline container with predicted logits/labels and metadata.
        segmentation_fnames: Human-readable class names aligned with logits.
        split_lesions_to_ccs: Whether to relabel lesion voxels by component.
        pred: CuPy array of predicted class indices.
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
            binary_mode: bool = False,
            precomputed_lung_mask: Optional[torch.Tensor] = None,
            vessel_cc_reconnect_config: Optional[VesselCCReconnectConfig] = None):
        """Initialize post-processor with sample data and configuration.

        Args:
            sample: Pipeline container with predicted logits/labels.
            segmentation_fnames: Human readable class names aligned with logits.
            split_lesions_to_ccs: Whether to relabel lesion voxels by component.
            binary_mode: Whether model uses sigmoid activation (True) or softmax (False).
            vessel_cc_reconnect_config: Final vessel CC reduction/reconnection settings.
        """
        self.sample = sample
        self.segmentation_fnames = segmentation_fnames
        self.split_lesions_to_ccs = split_lesions_to_ccs
        self.binary_mode = binary_mode
        self.precomputed_lung_mask = precomputed_lung_mask
        self.vessel_cc_reconnect_config = vessel_cc_reconnect_config or VesselCCReconnectConfig()
        self.vessel_reconnect_lung_mask: cp.ndarray | None = None
        self.vessel_reconnect_added_mask: cp.ndarray | None = None
        self.vessel_reconnect_stats: dict | None = None

        # Move predicted labels to CuPy for GPU morphological operations.
        self.pred = _torch_to_cupy(sample.volumes[PRED_SEG_INDICES])[0]
        if self.binary_mode:
            # Binary mode provides foreground only; treat background as implicit.
            self.has_background = False
            self.num_labels = 1
        else:
            self.has_background = True
            # A detector can legitimately emit an all-background labelmap. Its
            # observed maximum is then zero, but labels 1..N must still exist so
            # channel 0 remains background during final assembly.
            configured_labels = len(self.segmentation_fnames) + 1
            observed_labels = int(cp.max(self.pred).get()) + 1
            self.num_labels = max(configured_labels, observed_labels)
        self.processed_one_hot = cp.zeros(
            (self.num_labels, *self.pred.shape), dtype=cp.uint8)

        self.spacing = spacing_from_affine(sample.affine)

        # Extract label indices for each anatomical structure.
        label_offset = 1 if self.has_background else 0
        self.lungs_label = get_label_index_from_fnames(
            segmentation_fnames, 'lung', background_offset=label_offset)
        self.vessels_label = get_label_index_from_fnames(
            segmentation_fnames, 'vessel', background_offset=label_offset)
        self.airways_label = get_label_index_from_fnames(
            segmentation_fnames, 'airway', background_offset=label_offset)
        self.lesions_label = get_label_index_from_fnames(
            segmentation_fnames, 'lesion', background_offset=label_offset)

    def process(self) -> PipelineSample:
        """Execute full post-processing pipeline.

        Returns:
            The same sample with refined PRED_SEG_INDICES and probabilities.
        """
        # Step 1: Extract and refine the lung mask used for anatomical filtering.
        filled_lung_mask = self._extract_lung_mask()

        # Step 2: Process each anatomical structure using the filled lung mask as reference.
        lesion_ccs = self._process_anatomical_structures(filled_lung_mask)

        # Step 6: Final vessel CC reduction/reconnection.
        self._apply_final_vessel_cc_reconnection()

        # Finalize segmentation and update sample.
        self._finalize_segmentation(lesion_ccs)

        return self.sample

    def _extract_lung_mask(self) -> cp.ndarray:
        """Extract refined lung mask and fill it.

        Returns:
            Binary CuPy mask of filled lung for filtering other structures.
        """
        if self.lungs_label is not None:
            if self.precomputed_lung_mask is not None:
                refined_lung_mask = cp.asarray(
                    self.precomputed_lung_mask.detach().cpu().numpy()).astype(bool).squeeze(0)
            else:
                refined_lung_mask = self._compute_refined_lung_mask()

            self.processed_one_hot[self.lungs_label] = refined_lung_mask.astype(
                cp.uint8)
            self.vessel_reconnect_lung_mask = refined_lung_mask.astype(bool)

            segmentation_for_fill = self.pred.copy()
            segmentation_for_fill[segmentation_for_fill ==
                                  self.lungs_label] = 0
            segmentation_for_fill[refined_lung_mask.astype(
                bool)] = self.lungs_label
            preserved_labels = tuple(
                int(label)
                for label in (
                    self.lungs_label,
                    self.vessels_label,
                    self.airways_label,
                    self.lesions_label,
                )
                if label is not None
            )
            return cp.asarray(create_filled_lung_mask(
                segmentation_for_fill,
                lung_label=int(self.lungs_label),
                preserved_labels=preserved_labels,
                closing_radius=_LUNG_FILL_CLOSING_RADIUS,
            )).astype(bool)
        else:
            # Fallback: try to load a lung segmentation mask from nifti file.
            return self._load_fallback_lung_mask()

    def _compute_refined_lung_mask(self) -> cp.ndarray:
        lung_mask = self._get_label_mask(self.lungs_label)
        return self._get_largest_central_lung_ccs(lung_mask, max_components=2)

    def _load_fallback_lung_mask(self) -> cp.ndarray:
        """Load lung segmentation from nifti file if available.

        Returns:
            Binary CuPy mask of filled lung, or full volume if unavailable.
        """
        ct_path = self.sample.volumes.get(
            FILENAME) or self.sample.volumes.get('filename')
        if ct_path is not None:
            lung_seg_path = Path(ct_path).parent / 'lung_tissue_seg.nii.gz'
            if lung_seg_path.exists():
                try:
                    lung_seg_nib = nib.load(lung_seg_path)
                    # The mask is stored in scan geometry; postprocessing uses the working grid.
                    affine = _affine_to_numpy(self.sample.affine)
                    if (lung_seg_nib.shape != self.pred.shape
                            or not np.allclose(lung_seg_nib.affine, affine)):
                        lung_seg_nib = resample_from_to(
                            lung_seg_nib, (self.pred.shape, affine), order=0)
                    lung_seg_np = np.asanyarray(
                        lung_seg_nib.dataobj, dtype=bool)
                    lung_seg_cp = cp.asarray(lung_seg_np)
                    lung_seg_cp = cp.asarray(create_filled_lung_mask(
                        lung_seg_cp.astype(cp.uint8),
                        lung_label=1,
                        preserved_labels=(1,),
                        closing_radius=_LUNG_FILL_CLOSING_RADIUS,
                    ))
                    self.vessel_reconnect_lung_mask = lung_seg_cp.astype(bool)
                    return lung_seg_cp.astype(bool)
                except Exception:
                    pass

        # Final fallback: use full volume.
        full_mask = cp.ones(self.pred.shape, dtype=bool)
        self.vessel_reconnect_lung_mask = full_mask
        return full_mask

    def _process_anatomical_structures(self, dilated_lung_mask: cp.ndarray) -> cp.ndarray | None:
        """Process all anatomical structures (vessels, airways, lesions).

        Args:
            dilated_lung_mask: Binary CuPy mask of the refined, dilated lung used for filtering.

        Returns:
            Lesion connected components if split_lesions_to_ccs is True, else None.
        """
        lesion_ccs = None
        num_labels = self.num_labels

        for label_idx in range(num_labels):
            if self.lungs_label is not None and label_idx == self.lungs_label:
                # Already processed in _extract_lung_mask.
                continue
            elif self.vessels_label is not None and label_idx == self.vessels_label:
                self.processed_one_hot[label_idx] = self._process_vessels(
                    dilated_lung_mask)
            elif self.airways_label is not None and label_idx == self.airways_label:
                self.processed_one_hot[label_idx] = self._process_airways(
                    dilated_lung_mask)
            elif self.lesions_label is not None and label_idx == self.lesions_label:
                lesion_ccs = self._process_lesions(dilated_lung_mask)
            else:
                self.processed_one_hot[label_idx] = self._get_label_mask(
                    label_idx).astype(cp.uint8)

        return lesion_ccs

    def _process_vessels(self, dilated_lung_mask: cp.ndarray) -> cp.ndarray:
        """Filter and refine vessel segmentation.

        Args:
            dilated_lung_mask: Binary CuPy mask of the refined, dilated lung.

        Returns:
            Refined vessel mask.
        """
        filtered_vessels = _filter_ccs_by_overlap(
            self._get_label_mask(self.vessels_label), dilated_lung_mask)
        return _filter_tubular_branchy_ccs(
            filtered_vessels,
            spacing=self.spacing,
            min_size=10,
            tubular_thresh=0.9,
            branchy_thresh=0.9)

    def _process_airways(self, dilated_lung_mask: cp.ndarray) -> cp.ndarray:
        """Filter and refine airway segmentation.

        Args:
            dilated_lung_mask: Binary CuPy mask of the refined, dilated lung.

        Returns:
            Refined airway mask.
        """
        filtered_airways = _filter_ccs_by_overlap(
            self._get_label_mask(self.airways_label), dilated_lung_mask)
        return _filter_tubular_branchy_ccs(
            filtered_airways,
            spacing=self.spacing,
            min_size=10,
            tubular_thresh=0.9,
            branchy_thresh=0.9)

    def _process_lesions(self, dilated_lung_mask: cp.ndarray) -> cp.ndarray | None:
        """Filter and refine lesion segmentation with the shared lesion eligibility rule.

        Args:
            dilated_lung_mask: Binary CuPy mask of the refined, dilated lung.

        Returns:
            Lesion connected components if split_lesions_to_ccs is True, else None.
        """
        filtered_lesions = _filter_ccs_by_overlap(
            self._get_label_mask(self.lesions_label), dilated_lung_mask)
        filtered_lesions = _filter_lesion_components(
            filtered_lesions, spacing=self.spacing)
        self.processed_one_hot[self.lesions_label] = filtered_lesions

        if self.split_lesions_to_ccs:
            structure = cndi.generate_binary_structure(3, 1)
            lesion_ccs, _ = cndi.label(
                self.processed_one_hot[self.lesions_label] > 0, structure=structure)
            return lesion_ccs
        return None

    def _apply_final_vessel_cc_reconnection(self) -> None:
        """Apply final vessel CC reduction/reconnection before labelmap assembly."""
        if self.vessels_label is None:
            return
        if self.vessel_cc_reconnect_config is None or not self.vessel_cc_reconnect_config.enabled:
            return

        vessel_mask = self.processed_one_hot[self.vessels_label] > 0
        if not bool(cp.any(vessel_mask).item()):
            self.vessel_reconnect_added_mask = cp.zeros_like(
                vessel_mask, dtype=bool)
            return

        lung_mask = self.vessel_reconnect_lung_mask
        if lung_mask is None:
            raise ValueError(
                'Vessel CC reconnection requires a processed lung mask.')

        ct_img = _sample_ct_numpy(self.sample)
        affine = _affine_to_numpy(self.sample.affine)

        try:
            result = reduce_and_reconnect_vessel_mask(
                vessel_mask=cp.asnumpy(vessel_mask),
                lung_mask=cp.asnumpy(lung_mask),
                ct_img=ct_img,
                affine=affine,
                config=self.vessel_cc_reconnect_config,
            )
        except Exception as exc:
            logging.warning(
                'Vessel CC reconnection failed; keeping pre-reconnection vessel mask: %s', exc)
            self.vessel_reconnect_added_mask = cp.zeros_like(
                vessel_mask, dtype=bool)
            return

        fallback_reason = result.stats.get('fallback_reason')
        if fallback_reason is not None:
            logging.warning(
                'Vessel CC reconnection fell back to small-CC filtering only: %s', fallback_reason)

        final_vessels = cp.asarray(
            result.final_mask.astype(np.uint8, copy=False))
        final_vessel_voxels = final_vessels.astype(bool)

        # Bridge voxels can be inside the processed lung channel. Clear other
        # foreground channels so vessels win during final argmax assembly.
        for label_idx in range(self.processed_one_hot.shape[0]):
            if label_idx == self.vessels_label:
                continue
            if self.has_background and label_idx == 0:
                continue
            self.processed_one_hot[label_idx][final_vessel_voxels] = 0

        self.processed_one_hot[self.vessels_label] = final_vessels
        self.vessel_reconnect_added_mask = cp.asarray(
            result.added_bridge_mask.astype(bool, copy=False))
        self.vessel_reconnect_stats = result.stats

    def _finalize_segmentation(self, lesion_ccs: cp.ndarray | None):
        """Reassemble final segmentation and update sample.

        Args:
            lesion_ccs: Lesion connected components if split_lesions_to_ccs is True.
        """
        if self.has_background and self.processed_one_hot.shape[0] > 1:
            # Ensure class 0 stays background wherever no other label occupies a voxel.
            occupied = cp.max(self.processed_one_hot[1:], axis=0) > 0
            self.processed_one_hot[0] = (~occupied).astype(cp.uint8)
            final_pred = cp.argmax(self.processed_one_hot, axis=0)
        else:
            final_pred = self.processed_one_hot[0].astype(cp.uint8)

        # Lesions are detections and must take precedence over anatomical
        # semantic masks at the same voxel.  Without this explicit assignment,
        # argmax resolves a lung/pleura (lower-index) tie ahead of a lesion.
        if self.lesions_label is not None:
            lesions_seg = self.processed_one_hot[self.lesions_label] > 0
            if self.split_lesions_to_ccs and lesion_ccs is not None:
                final_pred[lesions_seg] = lesion_ccs[lesions_seg] + \
                    self.lesions_label - 1
            else:
                final_pred[lesions_seg] = self.lesions_label

        device = self.sample.volumes[PRED_SEG_INDICES].device
        self.sample.volumes[PRED_SEG_INDICES] = _cupy_to_torch(
            final_pred, device=device).unsqueeze(0)

        # For sigmoid models (binary_mode=True), keep raw probabilities unchanged.
        # For softmax models, adjust background probabilities to match new segmentation.
        if not self.binary_mode and PRED_SEG_PROBS in self.sample.volumes:
            probs = self.sample.volumes[PRED_SEG_PROBS]

            if (
                self.vessel_reconnect_added_mask is not None
                and self.vessels_label is not None
                and self.vessels_label < probs.shape[0]
            ):
                added_mask = _cupy_to_torch(
                    self.vessel_reconnect_added_mask, device=device).bool()
                if bool(added_mask.any().item()):
                    probs = probs.clone()
                    probs[:, added_mask] = 0.0
                    probs[self.vessels_label, added_mask] = 1.0

            bg_mask = (self.sample.volumes[PRED_SEG_INDICES] == 0)
            bg_mask = bg_mask.expand_as(probs)

            # Softmax model: set background class probability to 1.0 where segmentation is 0
            bg_probs = torch.zeros_like(probs)
            bg_probs[0] = 1.0
            self.sample.volumes[PRED_SEG_PROBS] = torch.where(
                bg_mask, bg_probs, probs)

    def _get_label_mask(self, label_idx: int | None) -> cp.ndarray:
        if label_idx is None:
            return cp.zeros(self.pred.shape, dtype=bool)
        if self.has_background:
            return (self.pred == label_idx)
        return (self.pred > 0)

    def _get_largest_central_lung_ccs(
            self,
            mask: cp.ndarray,
            max_components: int = 2,
            min_voxels: int = 5e5,
            axial_boundary_margin: int = 5,
            max_axial_boundary_fraction: float = 0.005,
            boundary_fraction_fallback_tol: float = 0.005) -> cp.ndarray:
        """Extract the 1-2 largest, most central connected components as lung mask.

        This handles the typical case of two separate lung lobes, or a single
        connected component when lungs are bridged (e.g., near trachea).

        The filtering pipeline:
            1. Filter by minimum size.
            2. Prefer CCs with low axial boundary contact fraction within
               `axial_boundary_margin`.
            3. Return up to max_components most central remaining CCs.

        Args:
            mask: Binary CuPy mask of the lung prediction.
            max_components: Maximum number of components to keep (typically 2).
            min_voxels: Minimum voxels for a component to be considered a lung.
            axial_boundary_margin: Minimum distance (in voxels) from the axial
                (y and x) boundaries used to define boundary-contact voxels.
            max_axial_boundary_fraction: Maximum allowed fraction of CC voxels
                that lie within the axial boundary margin.
            boundary_fraction_fallback_tol: If no CC passes
                `max_axial_boundary_fraction`, keep CCs whose boundary-contact
                fraction is within this tolerance from the minimum fraction.

        Returns:
            Binary CuPy mask containing only the selected lung component(s).
        """
        structure = cndi.generate_binary_structure(3, 3)
        labeled, num_features = cndi.label(
            mask.astype(bool), structure=structure)

        if num_features == 0:
            return cp.zeros_like(mask, dtype=bool)

        component_sizes = cp.bincount(
            labeled.ravel(), minlength=num_features + 1)[1:]
        component_indices = cp.arange(1, num_features + 1, dtype=labeled.dtype)

        # Step 1: Filter components by minimum size.
        size_valid_mask = component_sizes >= min_voxels
        valid_indices = component_indices[size_valid_mask]

        if valid_indices.size == 0:
            # Fallback: take the single largest component regardless of size.
            largest_idx = int(cp.argmax(component_sizes).item()) + 1
            return labeled == largest_idx

        # Step 2: Quantify how much each CC occupies axial boundary bands.
        shape_z, shape_y, shape_x = mask.shape
        filtered_indices = []
        boundary_fractions = []

        for idx in valid_indices.tolist():
            coords = cp.argwhere(labeled == idx)
            if coords.size == 0:
                continue

            y = coords[:, 1]
            x = coords[:, 2]
            in_axial_margin = (
                (y < axial_boundary_margin)
                | (y >= (shape_y - axial_boundary_margin))
                | (x < axial_boundary_margin)
                | (x >= (shape_x - axial_boundary_margin))
            )
            boundary_fraction = float(
                cp.mean(in_axial_margin.astype(cp.float32)).item())

            if boundary_fraction <= float(max_axial_boundary_fraction):
                filtered_indices.append(idx)
                boundary_fractions.append(boundary_fraction)

        # If all CCs exceed threshold, fall back to the least boundary-touching ones.
        if not filtered_indices:
            min_fraction = None
            all_indices = []
            all_fractions = []

            for idx in valid_indices.tolist():
                coords = cp.argwhere(labeled == idx)
                if coords.size == 0:
                    continue

                y = coords[:, 1]
                x = coords[:, 2]
                in_axial_margin = (
                    (y < axial_boundary_margin)
                    | (y >= (shape_y - axial_boundary_margin))
                    | (x < axial_boundary_margin)
                    | (x >= (shape_x - axial_boundary_margin))
                )
                frac = float(
                    cp.mean(in_axial_margin.astype(cp.float32)).item())
                all_indices.append(idx)
                all_fractions.append(frac)
                if min_fraction is None or frac < min_fraction:
                    min_fraction = frac

            if min_fraction is None:
                largest_idx = int(cp.argmax(component_sizes).item()) + 1
                return labeled == largest_idx

            tol = float(boundary_fraction_fallback_tol)
            filtered_indices = [
                idx for idx, frac in zip(all_indices, all_fractions)
                if frac <= (min_fraction + tol)
            ]
            boundary_fractions = [
                frac for frac in all_fractions
                if frac <= (min_fraction + tol)
            ]

        # Step 3: Select up to max_components that are central among the
        # boundary-contact-filtered candidates.
        volume_center = cp.asarray(
            [shape_z / 2.0, shape_y / 2.0, shape_x / 2.0], dtype=cp.float32)
        centroid_distances = []
        for idx in filtered_indices:
            coords = cp.argwhere(labeled == idx).astype(cp.float32)
            centroid = cp.mean(coords, axis=0)
            distance = cp.linalg.norm(centroid - volume_center)
            centroid_distances.append(float(distance.item()))

        # Rank by centrality first, then by lower boundary-contact fraction.
        ranked = sorted(
            zip(filtered_indices, boundary_fractions, centroid_distances),
            key=lambda item: (item[2], item[1])
        )
        selected = cp.asarray(
            [idx for idx, _, _ in ranked[:max_components]], dtype=labeled.dtype)

        return cp.isin(labeled, selected)


def post_process_segmentation(
    sample: PipelineSample,
    segmentation_fnames: Sequence[str],
    split_lesions_to_ccs: bool,
        binary_mode: bool = False,
        precomputed_lung_mask: Optional[torch.Tensor] = None,
        device: Optional[Union[str, torch.device, int]] = None,
        vessel_cc_reconnect_config: Optional[VesselCCReconnectConfig] = None) -> PipelineSample:
    """Post-process raw network predictions using only the predicted segmentation.

    This is a convenience wrapper around SegmentationPostProcessor class.

    Args:
        sample: Pipeline container with predicted logits/labels.
        segmentation_fnames: Human readable class names aligned with logits.
        split_lesions_to_ccs: Whether to relabel lesion voxels by component.
        binary_mode: Whether model uses sigmoid activation (True) or softmax (False).
        vessel_cc_reconnect_config: Optional final vessel CC reduction/reconnection settings.

    Returns:
        The same `sample` with refined `PRED_SEG_INDICES` and probabilities.
    """
    cupy_device: Optional[int] = _resolve_cupy_device(sample, device)

    try:
        if cupy_device is None:
            processor = SegmentationPostProcessor(sample,
                                                  segmentation_fnames,
                                                  split_lesions_to_ccs,
                                                  binary_mode,
                                                  precomputed_lung_mask=precomputed_lung_mask,
                                                  vessel_cc_reconnect_config=vessel_cc_reconnect_config)
            return processor.process()

        with cp.cuda.Device(cupy_device):
            processor = SegmentationPostProcessor(sample,
                                                  segmentation_fnames,
                                                  split_lesions_to_ccs,
                                                  binary_mode,
                                                  precomputed_lung_mask=precomputed_lung_mask,
                                                  vessel_cc_reconnect_config=vessel_cc_reconnect_config)
            return processor.process()
    except cp.cuda.memory.OutOfMemoryError as exc:
        logging.warning(
            'CuPy postprocessing OOM on cuda:%s (%s). Returning raw segmentation without postprocessing for this case.',
            cupy_device if cupy_device is not None else 'unknown',
            exc,
        )
        return sample


def extract_processed_lung_mask(
    sample: PipelineSample,
    segmentation_fnames: Sequence[str],
        binary_mode: bool = False,
        device: Optional[Union[str, torch.device, int]] = None) -> Optional[torch.Tensor]:
    """Return postprocessed lung mask only (shape [1, z, y, x]) for reuse.

    This applies only lung refinement (largest central CCs) and avoids full
    multi-label postprocessing.
    """
    cupy_device: Optional[int] = _resolve_cupy_device(sample, device)
    if cupy_device is None:
        processor = SegmentationPostProcessor(
            sample, segmentation_fnames, split_lesions_to_ccs=False, binary_mode=binary_mode)
    else:
        with cp.cuda.Device(cupy_device):
            processor = SegmentationPostProcessor(
                sample, segmentation_fnames, split_lesions_to_ccs=False, binary_mode=binary_mode)

    if processor.lungs_label is None:
        return None

    if cupy_device is None:
        lung_mask_cp = processor._compute_refined_lung_mask().astype(cp.uint8)
        lung_mask_np = cp.asnumpy(lung_mask_cp)
    else:
        with cp.cuda.Device(cupy_device):
            lung_mask_cp = processor._compute_refined_lung_mask().astype(cp.uint8)
            lung_mask_np = cp.asnumpy(lung_mask_cp)

    device = sample.volumes[PRED_SEG_INDICES].device
    return torch.tensor(lung_mask_np, device=device, dtype=torch.uint8).unsqueeze(0)


def _filter_ccs_by_overlap(
        mask: cp.ndarray,
        reference_mask: cp.ndarray,
        connectivity: int = 3) -> cp.ndarray:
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


def _filter_lesion_components(
        mask: cp.ndarray,
        spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
        connectivity: int = 3) -> cp.ndarray:
    """Apply the shared lesion size rule without copying the full mask to NumPy.

    CuPy does not expose ``find_objects``, so this helper keeps labeling on the
    device and only materializes per-component bounding-box statistics on the
    host. That avoids the full-volume CPU round-trip in the inference hot path.
    """
    structure = cndi.generate_binary_structure(3, connectivity)
    labeled, num_features = cndi.label(mask.astype(bool), structure=structure)

    if num_features == 0:
        return cp.zeros_like(mask, dtype=bool)

    spacing_np = np.asarray(spacing, dtype=np.float64)
    voxel_volume_mm3 = float(np.prod(spacing_np))
    keep_labels: list[int] = []

    foreground_coords = cp.argwhere(labeled)
    foreground_labels = labeled[tuple(foreground_coords.T)]
    for label_id in range(1, int(num_features) + 1):
        coords = foreground_coords[foreground_labels == label_id]
        if coords.size == 0:
            continue

        mins = cp.min(coords, axis=0)
        maxs = cp.max(coords, axis=0)
        axis_lengths_mm = cp.asnumpy(
            maxs - mins + 1).astype(np.float64, copy=False) * spacing_np
        component = measure_lesion_component(
            label_id=label_id,
            voxel_count=int(coords.shape[0]),
            axis_lengths_mm=axis_lengths_mm,
            voxel_volume_mm3=voxel_volume_mm3,
        )
        if keep_lesion_component(component):
            keep_labels.append(label_id)

    if not keep_labels:
        return cp.zeros_like(mask, dtype=bool)

    keep_labels_cp = cp.asarray(keep_labels, dtype=labeled.dtype)
    return cp.isin(labeled, keep_labels_cp)


def _dilate_lung_mask(
        mask: cp.ndarray,
        iterations: int = 3) -> cp.ndarray:
    """Dilate a lung mask using 3D 6-connected binary dilation."""
    structure = cndi.generate_binary_structure(3, 1)
    dilated = mask.astype(bool)
    for _ in range(max(int(iterations), 0)):
        dilated = cndi.binary_dilation(
            dilated, structure=structure, iterations=1)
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

    foreground_coords = cp.argwhere(lbl)
    foreground_labels = lbl[tuple(foreground_coords.T)]
    for label_id in candidate_labels.tolist():
        coords = foreground_coords[foreground_labels == label_id]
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
        non_compactness = float(
            cp.clip(cp.asarray(1.0 - fill_ratio), 0.0, 1.0).item())

        if non_compactness > branchy_thresh:
            keep_labels.append(label_id)

    if not keep_labels:
        return cp.zeros_like(mask, dtype=bool)

    keep_labels_cp = cp.asarray(keep_labels, dtype=lbl.dtype)
    return cp.isin(lbl, keep_labels_cp)


def _sample_ct_numpy(sample: PipelineSample) -> np.ndarray | None:
    """Return sample CT/image data as a 3D NumPy array when available."""
    ct_volume = sample.volumes.get(IMG)
    if not isinstance(ct_volume, torch.Tensor):
        return None

    ct_np = ct_volume.detach().cpu().numpy()
    if ct_np.ndim == 4 and ct_np.shape[0] == 1:
        ct_np = ct_np[0]
    if ct_np.ndim != 3:
        return None
    return ct_np.astype(np.float32, copy=False)


def _affine_to_numpy(affine: torch.Tensor | np.ndarray | None) -> np.ndarray | None:
    """Return affine as NumPy for CPU vessel reconnection."""
    if affine is None:
        return None
    if isinstance(affine, torch.Tensor):
        return affine.detach().cpu().numpy()
    return np.asarray(affine)


def _torch_to_cupy(tensor: torch.Tensor) -> cp.ndarray:
    """Convert torch tensor to CuPy with DLPack when possible."""
    tensor_detached = tensor.detach()
    if tensor_detached.device.type == 'cuda':
        return cp.from_dlpack(torch.utils.dlpack.to_dlpack(tensor_detached.contiguous()))
    return cp.asarray(tensor_detached.cpu().numpy())


def _resolve_cupy_device(
        sample: PipelineSample,
        device: Optional[Union[str, torch.device, int]]) -> Optional[int]:
    """Resolve which CUDA device CuPy should use for postprocessing."""
    if not torch.cuda.is_available():
        return None

    if isinstance(device, int):
        return int(device)

    if isinstance(device, str):
        if device.startswith('cuda:'):
            return int(device.split(':', 1)[1])
        if device == 'cuda':
            return torch.cuda.current_device()
        return None

    if isinstance(device, torch.device):
        if device.type != 'cuda':
            return None
        return torch.cuda.current_device() if device.index is None else int(device.index)

    pred_tensor = sample.volumes[PRED_SEG_INDICES]
    if isinstance(pred_tensor, torch.Tensor) and pred_tensor.device.type == 'cuda':
        return torch.cuda.current_device() if pred_tensor.device.index is None else int(pred_tensor.device.index)

    return torch.cuda.current_device()


def _cupy_to_torch(array: cp.ndarray, device: torch.device) -> torch.Tensor:
    """Convert CuPy array to torch tensor with DLPack when possible."""
    if device.type == 'cuda':
        tensor = torch.utils.dlpack.from_dlpack(array.toDlpack())
        return tensor.to(device)
    return torch.from_numpy(cp.asnumpy(array)).to(device)
