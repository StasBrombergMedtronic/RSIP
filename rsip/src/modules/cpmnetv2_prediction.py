from __future__ import annotations

from itertools import product
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from rsip.src.config import Config
from rsip.src.data import AFFINE, IMG, TRUE_SEG_INDICES, normalize_orientation, normalize_spacing
from rsip.src.models.cpmnetv2 import (
    SEGMENTATION_LOGITS,
    decode_detections,
    finalize_detections,
    gate_semantic_segmentation,
    rasterize_boxes,
)
from rsip.src.utils.io import read_nifti

from .typings import DetectionRecord, PipelineSample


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


class CPMNetV2Predictor:
    def __init__(self, device: str):
        self.device = device

    def predict(
        self,
        model: torch.nn.Module,
        cfg: Config,
        sample: PipelineSample,
        *,
        model_name: str,
        preceding_lung_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[DetectionRecord]]:
        assert cfg.data.preprocessor is not None
        assert cfg.infer.sliding_window is not None and cfg.infer.detection is not None
        preprocessor = cfg.data.preprocessor[1]
        original_image = sample.volumes[IMG]
        if not isinstance(original_image, torch.Tensor) or sample.affine is None:
            raise TypeError('CPMNetV2 prediction requires loaded image and affine tensors.')
        original_shape = original_image.shape[-3:]
        original_roi = self._resolve_roi(sample, cfg, preceding_lung_mask, original_shape)

        working = {IMG: original_image, TRUE_SEG_INDICES: original_roi.to(torch.uint8), AFFINE: sample.affine}
        working, invert_orientation = normalize_orientation(working, cfg.data.orientation)
        working, invert_spacing = normalize_spacing(working, cfg.data.spacing)
        full_model_shape = working[IMG].shape[-3:]
        image_np = working[IMG].squeeze(0).cpu().numpy()
        roi_np = working[TRUE_SEG_INDICES].squeeze(0).cpu().numpy() > 0
        model_roi = preprocessor.dilate_roi(roi_np)
        image_np, cropped_affine, crop_slices = preprocessor.crop(
            image_np, model_roi, working[AFFINE].cpu().numpy())
        image_np = preprocessor.preprocess(
            image_np, None if model_roi is None else model_roi[crop_slices])
        image = torch.from_numpy(image_np).unsqueeze(0)

        sliding_window = cfg.infer.sliding_window
        detection = cfg.infer.detection
        starts = _tile_starts(image.shape[-3:], cfg.data.patch_size, sliding_window.overlap_size)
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
        with torch.no_grad():
            for offset in range(0, len(starts), sliding_window.batch_size):
                current_starts = starts[offset:offset + sliding_window.batch_size]
                batch = torch.stack([
                    _crop_pad(image, start, cfg.data.patch_size, preprocessor.pad_value)
                    for start in current_starts
                ]).to(self.device)
                output = model(batch)
                if has_segmentation_head:
                    assert semantic_sum is not None and semantic_counts is not None
                    patch_logits = output[SEGMENTATION_LOGITS].detach().float().cpu()
                    for start, logits in zip(current_starts, patch_logits):
                        _accumulate_semantic_logits(
                            semantic_sum, semantic_counts, logits, start)
                decoded = decode_detections(
                    output,
                    cfg.data.patch_size,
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
        retained = self._finalize(candidates, cfg)
        if has_segmentation_head:
            assert semantic_sum is not None and semantic_counts is not None
            assert cfg.infer.mask_refinement is not None
            merged_logits = semantic_sum / semantic_counts.clamp_min(1)
            indices, probs, survival = gate_semantic_segmentation(
                [retained],
                merged_logits.unsqueeze(0),
                box_expansion_factor=cfg.infer.mask_refinement.box_expansion_factor,
                segmentation_weights=cfg.infer.segmentation_weights,
            )
            row_survival = survival[0]
            max_candidate_score = float(candidates[:, 1].max()) if len(candidates) else 0.0
            raw_foreground_ratio = float(
                (merged_logits.argmax(dim=0) > 0).float().mean())
            logging.info(
                'CPMNetV2 raw diagnostics: candidates=%d max_score=%.4f retained=%d '
                'raw_seg_foreground_ratio=%.8f gate_survivors=%d.',
                len(candidates), max_candidate_score, len(retained),
                raw_foreground_ratio, sum(row_survival),
            )
        else:
            class_thresholds = detection.score_thresholds(
                len(cfg.data.segmentation_fnames))
            indices, probs = rasterize_boxes(
                [retained], image.shape[-3:], len(cfg.data.segmentation_fnames), class_thresholds)
            row_survival = [True] * len(retained)
        full_indices = torch.zeros((1, *full_model_shape), dtype=indices.dtype)
        full_probs = torch.zeros((len(cfg.data.segmentation_fnames) + 1, *full_model_shape), dtype=probs.dtype)
        full_probs[0] = 1
        full_indices[(slice(None), *crop_slices)] = indices[0]
        full_probs[(slice(None), *crop_slices)] = probs[0]
        roi_model = torch.zeros(full_model_shape, dtype=torch.bool)
        roi_model[crop_slices] = True

        model_affine = torch.as_tensor(cropped_affine, dtype=working[AFFINE].dtype)
        # Labels and ROI masks must use the discrete segmentation inversion
        # mode (nearest neighbour). Treating them as IMG uses bilinear spacing
        # inversion and can fragment small rasterized detector boxes.
        indices_original = invert_orientation(
            invert_spacing(full_indices, key=TRUE_SEG_INDICES), key=TRUE_SEG_INDICES,
        ).round().long()
        probs_original = invert_orientation(invert_spacing(full_probs)).float()
        if has_segmentation_head:
            accepted_original = indices_original.squeeze(0) > 0
            probs_original[:, ~accepted_original] = 0
            probs_original[0, ~accepted_original] = 1
        roi_original = invert_orientation(
            invert_spacing(roi_model.unsqueeze(0), key=TRUE_SEG_INDICES), key=TRUE_SEG_INDICES,
        ).bool()
        records = [
            self._record(
                row, model_affine, sample.affine, cfg.data.segmentation_fnames,
                model_name, survived,
            )
            for row, survived in zip(retained, row_survival)
        ]
        return indices_original, probs_original, roi_original, records

    def _resolve_roi(self, sample: PipelineSample, cfg: Config, preceding: torch.Tensor | None,
                     shape: Sequence[int]) -> torch.Tensor:
        if preceding is not None and preceding.any():
            logging.info('CPMNetV2 ROI source: processed preceding-model lung prediction.')
            return preceding.bool()
        source = (sample.attributes or {}).get('_source_image_filename')
        if source:
            assert cfg.data.preprocessor is not None
            lung_mask_filename = getattr(cfg.data.preprocessor[1], 'lung_mask_filename', None)
            sibling = Path(source).parent / lung_mask_filename if lung_mask_filename else None
            if sibling is not None and sibling.is_file():
                mask, affine = read_nifti(sibling)
                if mask.shape[-3:] == tuple(shape) and torch.allclose(affine.to(sample.affine), sample.affine):
                    logging.info('CPMNetV2 ROI source: sibling %s.', sibling.name)
                    return mask > 0
                logging.warning('Ignoring sibling lung mask with geometry different from the input scan: %s', sibling)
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
