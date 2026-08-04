from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from rsip.src.data import AFFINE, IMG, PRED_SEG_INDICES
from rsip.src.typings import TensorDict

from .postprocessing import extract_processed_lung_mask
from .typings import PipelineSample


class ModelOutputMerger:
    """Merge per-model predictions into a unified label/probability space."""

    def merge(
        self,
        combined_indices: Optional[torch.Tensor],
        combined_probs: Optional[torch.Tensor],
        combined_segmentation_fnames: List[str],
        model_indices: torch.Tensor,
        model_probs: torch.Tensor,
        model_segmentation_fnames: List[str],
        evaluated_region: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
        if combined_indices is None or combined_probs is None:
            return model_indices.clone(), model_probs.clone(), list(model_segmentation_fnames)

        merged_indices = combined_indices.clone()
        merged_probs = combined_probs.clone()
        merged_names = list(combined_segmentation_fnames)

        updated_region = model_probs[1:].sum(dim=0).gt(0) if evaluated_region is None else evaluated_region.bool()
        if updated_region.ndim == model_indices.ndim:
            if updated_region.shape[0] != 1:
                raise ValueError('evaluated_region must have a singleton channel dimension.')
            updated_region = updated_region.squeeze(0)
        if not updated_region.any():
            return merged_indices, merged_probs, merged_names

        for local_label, seg_fname in enumerate(model_segmentation_fnames, start=1):
            local_mask = model_indices.eq(local_label)
            existing_label = (merged_names.index(seg_fname) + 1) if seg_fname in merged_names else None

            if existing_label is None:
                merged_names.append(seg_fname)
                merged_probs = torch.cat([merged_probs, torch.zeros_like(merged_probs[:1])], dim=0)
                target_label = len(merged_names)
            else:
                target_label = existing_label

            target_update_region = updated_region.unsqueeze(0)
            merged_indices[(merged_indices == target_label) & target_update_region] = 0
            merged_probs[target_label][updated_region] = 0
            merged_indices[local_mask] = target_label
            merged_probs[target_label][updated_region] = model_probs[local_label][updated_region]

        foreground_prob_sum = merged_probs[1:].sum(dim=0)
        merged_probs[0][updated_region] = torch.clamp(1.0 - foreground_prob_sum[updated_region], min=0.0, max=1.0)

        return merged_indices, merged_probs, merged_names


class LungBboxPlanner:
    """Derive additional-model inference bbox from postprocessed main lung mask."""

    def __init__(self, device: str, *, enabled: bool) -> None:
        self._device = device
        self._enabled = enabled

    def derive_from_main(
        self,
        main_indices: torch.Tensor,
        main_segmentation_fnames: List[str],
        preprocessed_sample: TensorDict,
        *,
        binary_mode: bool,
    ) -> Tuple[Optional[Tuple[slice, slice, slice]], Optional[torch.Tensor]]:
        if not self._enabled:
            return None, None

        main_sample = PipelineSample(
            volumes={
                IMG: preprocessed_sample[IMG],
                PRED_SEG_INDICES: main_indices,
            },
            affine=preprocessed_sample[AFFINE],
        )
        lung_mask = extract_processed_lung_mask(
            main_sample,
            main_segmentation_fnames,
            binary_mode=binary_mode,
            device=self._device,
        )
        if lung_mask is None:
            return None, None

        return self._extract_bbox_slices_from_mask(lung_mask), lung_mask

    @staticmethod
    def _extract_bbox_slices_from_mask(mask: torch.Tensor) -> Optional[Tuple[slice, slice, slice]]:
        mask_3d = mask.squeeze(0).bool()
        if not mask_3d.any():
            return None

        coords = torch.nonzero(mask_3d)
        mins = coords.min(dim=0).values.tolist()
        maxs = coords.max(dim=0).values.tolist()

        return tuple(slice(int(min_idx), int(max_idx) + 1) for min_idx, max_idx in zip(mins, maxs))
