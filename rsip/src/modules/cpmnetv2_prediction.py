from __future__ import annotations

from itertools import product
import logging
import time
from typing import Any, Sequence

import numpy as np
import torch
from monai.data import MetaTensor
from monai.transforms import Spacing, SpatialResample
from scipy import ndimage

from rsip.src.config import Config
from rsip.src.data import AFFINE, CONTEXT_IMG, IMG, TRUE_SEG_INDICES, normalize_orientation
from rsip.src.models.cpmnetv2 import (
    SEGMENTATION_LOGITS,
    decode_detections,
    finalize_detections,
    gate_semantic_segmentation,
    rasterize_boxes,
)
from .typings import DetectionRecord, PipelineSample


def _normalize_lung_mask_spacing(sample: dict[str, torch.Tensor], spacing: Sequence[float] | None):
    """Resample the ROI once and retain discrete/continuous output inverses."""
    source = MetaTensor(sample[TRUE_SEG_INDICES], affine=sample[AFFINE])
    original_affine, original_shape = source.affine.clone(), source.shape[-3:]
    spaced = Spacing(spacing, mode='nearest', dtype=torch.float32)(source) if spacing else source
    target_affine = spaced.affine.clone()
    # Both keys describe the same mask; transfer it to CPU once.
    spaced = spaced.cpu()

    def invert(tensor: torch.Tensor, *, key: str = IMG) -> torch.Tensor:
        if not spacing:
            return tensor
        mode = 'nearest' if key == TRUE_SEG_INDICES else 'bilinear'
        return SpatialResample(mode=mode, dtype=torch.float32)(
            MetaTensor(tensor, affine=target_affine),
            dst_affine=original_affine, spatial_size=original_shape,
        )

    return {
        IMG: spaced, TRUE_SEG_INDICES: spaced,
        AFFINE: target_affine.to(dtype=torch.float32),
    }, invert


def _tile_starts(shape: Sequence[int], crop: Sequence[int], overlap: Sequence[int]) -> list[tuple[int, int, int]]:
    """Return the original SplitComb fixed-stride grid; overflow is padded at the high end."""
    axes = []
    for full, size, shared in zip(shape, crop, overlap):
        step = size - shared
        if step <= 0:
            raise ValueError('CPMNetV2 overlap_size must be smaller than patch_size.')
        count = max(1, int(np.ceil(float(full) / step)))
        axes.append([index * step for index in range(count)])
    return list(product(*axes))


def _crop_pad(image: torch.Tensor, start: Sequence[int], size: Sequence[int], pad_value: float) -> torch.Tensor:
    result = image.new_full((image.shape[0], *size), pad_value)
    source_slices = tuple(slice(value, min(value + length, image.shape[index + 1]))
                          for index, (value, length) in enumerate(zip(start, size)))
    destination_slices = tuple(slice(0, source.stop - source.start) for source in source_slices)
    result[(slice(None), *destination_slices)] = image[(slice(None), *source_slices)]
    return result


def _accumulate_semantic_logits(
    accumulator: torch.Tensor,
    counts: torch.Tensor,
    patch_logits: torch.Tensor,
    start: Sequence[int],
) -> None:
    """Average only the non-padded part of a high-end-padded SplitComb tile."""
    valid_sizes = [
        max(0, min(patch_logits.shape[axis + 1], accumulator.shape[axis + 1] - value))
        for axis, value in enumerate(start)
    ]
    if any(size == 0 for size in valid_sizes):
        return
    destination = tuple(
        slice(value, value + size) for value, size in zip(start, valid_sizes))
    source = tuple(slice(0, size) for size in valid_sizes)
    accumulator[(slice(None), *destination)] += patch_logits[(slice(None), *source)]
    counts[(slice(None), *destination)] += 1


def _lung_roi_overlay(image: np.ndarray, lung_roi: np.ndarray) -> np.ndarray:
    """Render the ROI boundary on one axial slice of the model's actual input.

    ``image`` is deliberately the post-crop, post-preprocessor image passed to
    CPMNetV2 (rather than the source CT), so this is a faithful geometry/debug
    artifact.  The slice with the largest ROI area makes the crop readily
    reviewable.
    """
    image = np.asarray(image, dtype=np.float32)
    lung_roi = np.asarray(lung_roi, dtype=bool)
    if image.shape != lung_roi.shape:
        raise ValueError('Model-input image and lung ROI must have identical shapes.')
    slice_index = int(np.argmax(lung_roi.sum(axis=(1, 2))))
    gray = np.clip((image[slice_index] + 1.0) * 127.5, 0, 255).astype(np.uint8)
    overlay = np.repeat(gray[..., None], 3, axis=-1)
    boundary = (ndimage.binary_dilation(lung_roi[slice_index])
                ^ ndimage.binary_erosion(lung_roi[slice_index]))
    overlay[boundary] = np.array([255, 0, 0], dtype=np.uint8)
    return overlay


class CPMNetV2Predictor:
    def __init__(self, device: str, *, verbose: bool = False):
        self.device = device
        self.verbose = verbose

    def _log_stage(self, stage: str, **details: Any) -> None:
        """Identify the last completed step, including memory before native calls."""
        if not self.verbose:
            return
        memory = {}
        try:
            import psutil
            process_memory = psutil.Process().memory_info()
            memory['process_rss_mb'] = round(process_memory.rss / 2**20)
            memory['process_committed_mb'] = round(process_memory.vms / 2**20)
            memory['system_available_mb'] = round(psutil.virtual_memory().available / 2**20)
        except ImportError:
            pass
        if str(self.device).startswith('cuda') and torch.cuda.is_available():
            memory['cuda_allocated_mb'] = round(torch.cuda.memory_allocated(self.device) / 2**20)
            memory['cuda_reserved_mb'] = round(torch.cuda.memory_reserved(self.device) / 2**20)
        logging.info('CPMNetV2 stage=%s details=%s memory=%s', stage, details, memory)

    def predict(
        self,
        model: torch.nn.Module,
        cfg: Config,
        sample: PipelineSample,
        *,
        model_name: str,
        preceding_lung_mask: torch.Tensor | None,

        return_probabilities: bool = False,
        debug_output: dict[str, Any] | None = None,
        debug_lung_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[DetectionRecord]] | tuple[torch.Tensor, torch.Tensor, list[DetectionRecord], torch.Tensor]:

        assert cfg.data.preprocessor is not None
        assert cfg.infer.sliding_window is not None and cfg.infer.detection is not None
        preprocessor = cfg.data.preprocessor[1]
        original_image = sample.volumes[IMG]
        if not isinstance(original_image, torch.Tensor) or sample.affine is None:
            raise TypeError('CPMNetV2 prediction requires loaded image and affine tensors.')
        original_shape = original_image.shape[-3:]
        started = time.perf_counter() if self.verbose else 0.0
        if self.verbose:
            self._log_stage('start', model=model_name, shape=tuple(original_image.shape),
                            dtype=str(original_image.dtype), device=str(original_image.device),
                            strides=original_image.stride(), target_spacing=cfg.data.spacing,
                            target_orientation=cfg.data.orientation, cpu_threads=torch.get_num_threads())
        original_roi = self._resolve_roi(preceding_lung_mask, original_shape)
        if self.verbose:
            self._log_stage('ROI resolved', shape=tuple(original_roi.shape), device=str(original_roi.device))
        if debug_lung_mask is not None and tuple(debug_lung_mask.shape) != tuple(original_roi.shape):
            raise ValueError('Debug lung mask must share the detector input shape.')

        if tuple(original_roi.shape) != tuple(original_image.shape):
            raise ValueError('Lung mask must share the detector input shape.')
        input_slices = tuple(slice(0, size) for size in original_shape)
        input_affine = sample.affine.clone()
        if preceding_lung_mask is not None and bool(preceding_lung_mask.any()):
            mask = original_roi.squeeze(0).bool()
            spacing = torch.linalg.vector_norm(input_affine[:3, :3], dim=0).cpu().numpy()
            model_spacing = cfg.data.spacing or tuple(spacing)
            margin_mm = max(
                30.0,
                (preprocessor.lung_dilation_iterations + preprocessor.lung_margin_voxels + 2)
                * max(model_spacing),
            )
            margin_voxels = np.ceil(margin_mm / spacing).astype(int)
            bounds = []
            for axis, (size, margin) in enumerate(zip(original_shape, margin_voxels)):
                indices = torch.nonzero(mask.any(dim=tuple(i for i in range(3) if i != axis))).flatten()
                bounds.append((max(0, int(indices[0]) - int(margin)),
                               min(size, int(indices[-1]) + 1 + int(margin))))
            input_slices = tuple(slice(start, stop) for start, stop in bounds)
            offset = input_affine.new_tensor([start for start, _ in bounds])
            input_affine[:3, 3] += input_affine[:3, :3] @ offset
            logging.info('CPMNetV2 early lung mask crop: %s of %s.',
                         tuple(stop - start for start, stop in bounds), tuple(original_shape))
        crop_key = (slice(None), *input_slices)
        geometry_device = torch.device(self.device)
        working = {
            IMG: original_roi[crop_key].to(device=geometry_device, dtype=torch.float32),
            TRUE_SEG_INDICES: original_roi[crop_key].to(device=geometry_device, dtype=torch.uint8),
            AFFINE: input_affine,
        }
        if self.verbose:
            self._log_stage('before normalize_orientation')
        working, invert_orientation = normalize_orientation(working, cfg.data.orientation)
        if self.verbose:
            self._log_stage('after normalize_orientation', shape=tuple(working[IMG].shape))
            self._log_stage('before normalize_spacing', affine=working[AFFINE].tolist())
        working, invert_spacing = _normalize_lung_mask_spacing(working, cfg.data.spacing)
        working[IMG] = working[IMG].cpu()
        working[TRUE_SEG_INDICES] = working[TRUE_SEG_INDICES].cpu()
        if self.verbose:
            self._log_stage('after normalize_spacing', shape=tuple(working[IMG].shape))
        debug_working = None
        if debug_lung_mask is not None:
            debug_working = {
                IMG: debug_lung_mask[crop_key].to(device=geometry_device, dtype=torch.float32),
                TRUE_SEG_INDICES: debug_lung_mask[crop_key].to(device=geometry_device, dtype=torch.uint8),
                AFFINE: input_affine,
            }
            debug_working, _ = normalize_orientation(debug_working, cfg.data.orientation)
            debug_working, _ = _normalize_lung_mask_spacing(debug_working, cfg.data.spacing)
            debug_working[IMG] = debug_working[IMG].cpu()
            debug_working[TRUE_SEG_INDICES] = debug_working[TRUE_SEG_INDICES].cpu()
            if tuple(debug_working[TRUE_SEG_INDICES].shape) != tuple(working[IMG].shape):
                raise RuntimeError('Debug lung mask diverged from the model-input geometry.')
        full_model_shape = working[IMG].shape[-3:]
        if self.verbose:
            self._log_stage('before CPU array conversion')
        roi_np = working[TRUE_SEG_INDICES].squeeze(0).cpu().numpy() > 0
        if self.verbose:
            self._log_stage('before ROI dilation', shape=roi_np.shape)
        model_roi = preprocessor.dilate_roi(roi_np)
        if self.verbose:
            self._log_stage('after ROI dilation; before crop')
        cropped_mask, cropped_affine, crop_slices = preprocessor.crop(
            roi_np, model_roi, working[AFFINE].cpu().numpy())
        if self.verbose:
            self._log_stage('after crop; before preprocessing', shape=cropped_mask.shape)

        cropped_roi = None if model_roi is None else model_roi[crop_slices]
        # Determine the final grid from the mask, then sample the CT only once.
        source_image = original_image.as_tensor() if isinstance(original_image, MetaTensor) else original_image
        source_ct = MetaTensor(
            source_image[crop_key].to(device=geometry_device, dtype=torch.float32), affine=input_affine)
        cropped_ct = SpatialResample(dtype=torch.float32)(
            source_ct, dst_affine=torch.as_tensor(cropped_affine, dtype=torch.float64),
            spatial_size=cropped_mask.shape,
        )
        cropped_image_np = cropped_ct.as_tensor().squeeze(0).cpu().numpy()
        del source_ct, cropped_ct
        image_np = preprocessor.preprocess(cropped_image_np, cropped_roi)
        if self.verbose:
            self._log_stage('after preprocessing', shape=image_np.shape)
        if debug_output is not None and cropped_roi is not None:
            debug_lung_roi = (
                cropped_roi if debug_working is None
                else debug_working[TRUE_SEG_INDICES].squeeze(0).cpu().numpy()[crop_slices] > 0
            )
            debug_output['model_input_lung_roi_overlay'] = _lung_roi_overlay(
                image_np, debug_lung_roi)
            debug_output['model_input_shape'] = tuple(image_np.shape)
            debug_output['model_input_crop_slices'] = tuple(
                (crop.start, crop.stop) for crop in crop_slices)

        image = torch.from_numpy(image_np).unsqueeze(0)
        context_image = None
        if cfg.uses_context_patch_input:
            context_shape = tuple(
                int(np.ceil(size / scale))
                for size, scale in zip(image.shape[-3:], cfg.data.context_patch_scale))
            context_image = torch.nn.functional.interpolate(
                image.unsqueeze(0), size=context_shape, mode='trilinear', align_corners=False,
            ).squeeze(0)

        sliding_window = cfg.infer.sliding_window
        detection = cfg.infer.detection
        starts = _tile_starts(image.shape[-3:], cfg.data.patch_size, sliding_window.overlap_size)
        if self.verbose:
            self._log_stage('before accumulator allocation', tiles=len(starts),
                            batch_size=sliding_window.batch_size, patch_size=cfg.data.patch_size)
        detections = []
        has_segmentation_head = bool(model._net.has_segmentation_head)
        semantic_sum = semantic_counts = None
        if has_segmentation_head:
            semantic_sum = torch.zeros(
                (len(cfg.data.segmentation_fnames) + 1, *image.shape[-3:]),
                dtype=torch.float32,
            )
            semantic_counts = torch.zeros(
                (1, *image.shape[-3:]), dtype=torch.float32)
        model.eval()
        if self.verbose:
            self._log_stage('before tiled inference')
        with torch.no_grad():
            for offset in range(0, len(starts), sliding_window.batch_size):
                if self.verbose and (offset == 0 or (offset // sliding_window.batch_size) % 10 == 0):
                    self._log_stage('tile batch start', offset=offset, total=len(starts))
                current_starts = starts[offset:offset + sliding_window.batch_size]
                batch = torch.stack([
                    _crop_pad(image, start, cfg.data.patch_size, preprocessor.pad_value)
                    for start in current_starts
                ]).to(self.device)
                if context_image is not None:
                    context_batch = torch.stack([
                        _crop_pad(
                            context_image,
                            tuple(int(round(offset / scale)) for offset, scale in zip(start, cfg.data.context_patch_scale)),
                            cfg.data.patch_size, preprocessor.pad_value,
                        )
                        for start in current_starts
                    ]).to(self.device)
                    output = model({IMG: batch, CONTEXT_IMG: context_batch})
                else:
                    output = model(batch)
                if self.verbose and offset == 0:
                    self._log_stage('first forward returned')
                prediction_levels = (
                    model.prediction_levels(output)
                    if hasattr(model, 'prediction_levels') else (output,))
                if has_segmentation_head:
                    assert semantic_sum is not None and semantic_counts is not None

                    patch_logits = (
                        model.prediction_segmentation_logits(output)
                        if hasattr(model, 'prediction_segmentation_logits')
                        else output[SEGMENTATION_LOGITS]
                    ).detach().cpu().float()

                    for start, logits in zip(current_starts, patch_logits):
                        _accumulate_semantic_logits(
                            semantic_sum, semantic_counts, logits, start)
                for level in prediction_levels:
                    decoded = decode_detections(
                        level, cfg.data.patch_size,
                        cls_activation=model._net.cls_activation,
                        score_threshold=detection.candidate_score_threshold,
                        top_k=detection.candidate_top_k,
                        nms_threshold=detection.candidate_nms_iou_threshold,
                        keep_per_class=detection.candidate_keep_per_class,
                    )
                    for start, rows in zip(current_starts, decoded):
                        rows = rows.detach().cpu()
                        if rows.numel():
                            rows[:, 2:5] += rows.new_tensor(start)
                            detections.append(rows)
        candidates = torch.cat(detections) if detections else torch.empty((0, 8))
        if self.verbose:
            self._log_stage('tiled inference finished; before finalize', candidates=len(candidates))
        retained = self._finalize(candidates, cfg)
        if self.verbose:
            self._log_stage('after finalize; before mask refinement', retained=len(retained))
        if has_segmentation_head:
            assert semantic_sum is not None and semantic_counts is not None
            assert cfg.infer.mask_refinement is not None
            merged_logits = semantic_sum / semantic_counts.clamp_min(1)
            indices, probabilities, survival = gate_semantic_segmentation(
                [retained],
                merged_logits.unsqueeze(0),
                box_expansion_factor=cfg.infer.mask_refinement.box_expansion_factor,
                segmentation_weights=cfg.infer.segmentation_weights,
            )
            row_survival = survival[0]
        else:
            class_thresholds = detection.score_thresholds(
                len(cfg.data.segmentation_fnames))
            indices, probabilities = rasterize_boxes(
                [retained], image.shape[-3:], len(cfg.data.segmentation_fnames), class_thresholds)
            row_survival = [True] * len(retained)
        full_indices = torch.zeros((1, *full_model_shape), dtype=indices.dtype)
        if self.verbose:
            self._log_stage('mask refinement finished; restoring full geometry')
        full_indices[(slice(None), *crop_slices)] = indices[0]
        full_probabilities = torch.zeros(
            (probabilities.shape[1], *full_model_shape), dtype=probabilities.dtype)
        full_probabilities[(slice(None), *crop_slices)] = probabilities[0]
        roi_model = torch.zeros(full_model_shape, dtype=torch.bool)
        roi_model[crop_slices] = True

        model_affine = torch.as_tensor(cropped_affine, dtype=working[AFFINE].dtype)
        # Labels and ROI masks must use the discrete segmentation inversion
        # mode (nearest neighbour). Treating them as IMG uses bilinear spacing
        # inversion and can fragment small rasterized detector boxes.
        indices_original = invert_orientation(
            invert_spacing(full_indices.to(geometry_device), key=TRUE_SEG_INDICES).cpu(), key=TRUE_SEG_INDICES,
        ).round().long()
        if self.verbose:
            self._log_stage('indices restored')
        roi_original = invert_orientation(
            invert_spacing(roi_model.unsqueeze(0).to(geometry_device), key=TRUE_SEG_INDICES).cpu(), key=TRUE_SEG_INDICES,
        ).bool()
        probabilities_original = invert_orientation(invert_spacing(full_probabilities.to(geometry_device)).cpu()).float()
        if self.verbose:
            self._log_stage('probabilities restored', elapsed_seconds=round(time.perf_counter() - started, 3))
        records = [
            self._record(
                row, model_affine, sample.affine, cfg.data.segmentation_fnames,
                model_name, survived,
            )
            for row, survived in zip(retained, row_survival)
        ]
        def restore_input_geometry(tensor: torch.Tensor) -> torch.Tensor:
            if tuple(tensor.shape[-3:]) == tuple(original_shape):
                return tensor
            restored = tensor.new_zeros((tensor.shape[0], *original_shape))
            restored[crop_key] = tensor
            return restored

        indices_original = restore_input_geometry(indices_original)
        roi_original = restore_input_geometry(roi_original)
        if return_probabilities:
            return indices_original, roi_original, records, restore_input_geometry(probabilities_original)
        return indices_original, roi_original, records

    def _resolve_roi(self, preceding: torch.Tensor | None, shape: Sequence[int]) -> torch.Tensor:
        if preceding is not None and preceding.any():
            logging.info('CPMNetV2 ROI source: supplied lung mask.')
            return preceding.bool()
        logging.warning('CPMNetV2 ROI source: full-scan fallback.')
        return torch.ones((1, *shape), dtype=torch.bool)

    @staticmethod
    def _finalize(candidates: torch.Tensor, cfg: Config) -> torch.Tensor:
        assert cfg.infer.detection is not None
        detection = cfg.infer.detection
        return finalize_detections(
            candidates,
            num_classes=len(cfg.data.segmentation_fnames),
            score_thresholds=detection.score_thresholds(
                len(cfg.data.segmentation_fnames)),
            nms_iou_threshold=detection.final_nms_iou_threshold,
            top_k_per_class=detection.final_top_k_per_class,
        )

    @staticmethod
    def _record(row: torch.Tensor, model_affine: torch.Tensor, original_affine: torch.Tensor,
                class_names: Sequence[str], model_name: str,
                survived_final_postprocessing: bool) -> DetectionRecord:
        lower = row[2:5] - row[5:8] / 2
        upper = row[2:5] + row[5:8] / 2
        corners = torch.tensor(list(product(*zip(lower.tolist(), upper.tolist()))), dtype=torch.float64)
        homogeneous = torch.cat((corners, torch.ones((8, 1), dtype=torch.float64)), dim=1)
        ras = homogeneous @ model_affine.to(torch.float64).T
        voxels = ras @ torch.linalg.inv(original_affine.to(torch.float64)).T
        return DetectionRecord(
            class_name=class_names[int(row[0])],
            score=float(row[1]),
            original_voxel_min=voxels[:, :3].min(dim=0).values.tolist(),
            original_voxel_max=voxels[:, :3].max(dim=0).values.tolist(),
            ras_mm_min=ras[:, :3].min(dim=0).values.tolist(),
            ras_mm_max=ras[:, :3].max(dim=0).values.tolist(),
            model_name=model_name,
            survived_final_postprocessing=survived_final_postprocessing,
        )
