import re
import nrrd
import numpy as np
from pathlib import Path
from itertools import permutations, product

from evo.lesion_detection.benchmark.lesion_pair_metrics import LesionPairMetrics
from evo.lesion_detection.benchmark.lesion_det_eval import match_lesion_pairs_by_dice

NON_LESION_LABELS: tuple[int, ...] = (0, 1, 2)
LESION_LABEL_MASK: int = 0x7F  # bits 0..6 = lesion id, bit 7 = pleura flag
MAYBE_NAME_FRAGMENTS = ("maybe",)
NOT_A_NODULE_NAME_FRAGMENTS = ("not a nodule", "not nodule", "nor a nodule")


def _segment_mask(seg: np.ndarray, header: dict, fragments: tuple[str, ...]) -> np.ndarray:
    """Union of the segments whose whitespace-normalised name contains any of ``fragments``.

    4D inputs hold one layer per segment; a 3D input ignores ``SegmentN_Layer``.
    """
    if seg.ndim == 4:
        list_first = str((header.get("kinds") or [""])[0]).lower() == "list"
        seg = seg if list_first or seg.shape[0] <= seg.shape[-1] else np.moveaxis(seg, -1, 0)
    elif seg.ndim != 3:
        raise ValueError(f"Expected a 3D or 4D segmentation, got shape {seg.shape}.")
    mask = np.zeros(seg.shape[-3:], dtype=bool)
    for key, name in header.items():
        match = re.fullmatch(r"Segment(\d+)_Name", str(key))
        if match and any(f in " ".join(str(name).lower().split()) for f in fragments):
            index = int(match.group(1))
            label = int(header.get(f"Segment{index}_LabelValue", index + 1))
            mask |= (seg if seg.ndim == 3 else seg[int(header.get(f"Segment{index}_Layer", 0))]) == label
    return mask


def _best_orientation(mask: np.ndarray, reference: np.ndarray) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """``(perm, flip_axes)`` of the transpose/flip of ``mask`` that best overlaps ``reference``."""
    candidates = [(perm, tuple(i for i, f in enumerate(flips) if f))
                  for perm in permutations(range(3)) if tuple(mask.shape[i] for i in perm) == reference.shape
                  for flips in product((False, True), repeat=3)]
    if not candidates:
        raise ValueError(f"No permutation of mask shape {mask.shape} matches {reference.shape}.")
    return max(candidates, key=lambda c: int((np.flip(np.transpose(mask, c[0]), c[1]) & reference).sum()))


def get_dropped_lesion_labels(volume: np.ndarray, nrrd_path: Path, non_lesion_labels: tuple[int, ...] = NON_LESION_LABELS,
                              drop_maybe: bool = True, drop_not_a_nodule: bool = True) -> set[int]:
    """GT lesion ids whose selected review-mask overlaps (summed per mask) reach the lesion size."""
    seg, header = nrrd.read(str(nrrd_path))
    maybe = _segment_mask(seg, header, MAYBE_NAME_FRAGMENTS)
    not_a_nodule = _segment_mask(seg, header, NOT_A_NODULE_NAME_FRAGMENTS)
    lesion_ids = (volume & LESION_LABEL_MASK).astype(np.int32)
    lesion_values = np.setdiff1d(np.unique(lesion_ids), list(non_lesion_labels))
    dropped = set()
    if lesion_values.size and (maybe.any() or not_a_nodule.any()):
        perm, flip_axes = _best_orientation(maybe if maybe.any() else not_a_nodule, lesion_ids >= lesion_values.min())
        maybe, not_a_nodule = (np.flip(np.transpose(m, perm), flip_axes) for m in (maybe, not_a_nodule))
        dropped = {int(v) for v in lesion_values
                   if drop_maybe * maybe[lesion_ids == v].sum() + drop_not_a_nodule * not_a_nodule[lesion_ids == v].sum()
                   >= (lesion_ids == v).sum()}
    return dropped


def _drop_gt_and_matched_pred(gt_lesions: list, pred_lesions: list, dropped_gt: set[int],
                              dice_threshold: float) -> tuple[list, list]:
    """Remove ``dropped_gt`` lesions and the predictions greedy-Dice matched to them."""
    pairs = [LesionPairMetrics(pred_lesion=p, gt_lesion=g) for p in pred_lesions for g in gt_lesions]
    dropped_pred = {p.pred_lesion_label for p in match_lesion_pairs_by_dice(pairs, dice_threshold)
                    if p.gt_lesion_label in dropped_gt}
    kept_gt = [g for g in gt_lesions if g.label not in dropped_gt]
    kept_pred = [p for p in pred_lesions if p.label not in dropped_pred]
    return kept_gt, kept_pred


def drop_filtered_lesion_pairs(case_id: str, gt_seg: np.ndarray, gt_lesions: list, pred_lesions: list,
                               nrrd_path: Path, dice_threshold: float, verbose: bool = True, *,
                               drop_maybe: bool = True, drop_not_a_nodule: bool = True) -> tuple[list, list]:
    """Drop GT lesions covered by the selected review masks and their greedy-Dice matched predictions.

    Filtering needs the review NRRD: a missing or unreadable file raises, so the case fails.
    """
    kept_gt, kept_pred = gt_lesions, pred_lesions
    if drop_maybe or drop_not_a_nodule:
        if not nrrd_path.exists():
            raise FileNotFoundError(f"Case {case_id}: review NRRD required for lesion filtering not found at {nrrd_path}")
        dropped_gt = get_dropped_lesion_labels(gt_seg, nrrd_path, drop_maybe=drop_maybe,
                                               drop_not_a_nodule=drop_not_a_nodule)
        if dropped_gt:
            kept_gt, kept_pred = _drop_gt_and_matched_pred(gt_lesions, pred_lesions, dropped_gt, dice_threshold)
            if verbose:
                print(f"  [lesion-filter] case {case_id}: dropped GT {sorted(dropped_gt)} "
                      f"(GT {len(gt_lesions)}->{len(kept_gt)}, PRED {len(pred_lesions)}->{len(kept_pred)})")
    return kept_gt, kept_pred
