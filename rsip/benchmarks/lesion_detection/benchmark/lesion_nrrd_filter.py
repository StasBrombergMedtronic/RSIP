"""Tools to filter / report the Slicer ``maybe`` / ``not a nodule`` masks
against the ground-truth lesion VTK volume used by the lesion benchmark.

Three CLI capabilities live here, sharing the same VTK I/O, the same axis
alignment logic, and the same per-lesion classification:

* ``filter`` — Read one ``STRUCTURED_POINTS`` VTK GT volume, zero the voxels
  covered by the requested NRRD masks, and write a new VTK next to it.
* ``report`` — For every connected lesion (label) in one GT VTK, report how
  many voxels overlap each NRRD mask and classify the outcome
  (``kept`` / ``removed_*`` / ``partial_*``).
* ``batch``  — Run ``filter`` over every case in an RSIP_BM Tunning folder
  and emit a CSV summary.

The benchmark itself only needs :func:`get_dropped_lesion_labels`, which
returns the lesion ids (0..127) that should be excluded from evaluation.

Voxel encoding used by ``evo.lesion_detection``:
    bits 0..6 = lesion id   (0=bg, 1=airways, 2=lung, 3..127 = lesion ids)
    bit 7     = pleura flag (adds 128 to the voxel value)
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from itertools import permutations, product
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import ndimage

from rsip.benchmarks.lesion_detection.benchmark.extract_maybe_and_not_a_nodule_masks import (
    extract_maybe_and_not_a_nodule_masks,
)

# --- Constants ----------------------------------------------------------------

NON_LESION_LABELS: tuple[int, ...] = (0, 1, 2)
LESION_LABEL_MASK: int = 0x7F  # voxel & 0x7F == voxel % 128

# Defaults used by the ``batch`` subcommand. Override on the command line.
DEFAULT_GT_ROOT = Path(r"C:\git\git\Scripts_Bar\RSIP_BM\Tunning\GT_0705")
DEFAULT_NRRD_ROOT = Path(
    r"\\10.246.45.42\RnD_Data\RnD_Confirmed_to_use_sources\RSIP\Development\Tunning_Ready"
)
DEFAULT_CASES = ("1", "3", "4", "5", "7", "9", "17", "20", "21", "29", "30", "37", "44", "45")
DEFAULT_GT_VTK_NAME = "correctred_annotation.vtk"
DEFAULT_NRRD_RELATIVE = Path("Lesions") / "lesions_overlap.seg.nrrd"
DEFAULT_OUT_SUFFIX = ".filtered.vtk"


# --- VTK STRUCTURED_POINTS I/O ------------------------------------------------

_VTK_NUMPY_DTYPES = {
    "unsigned_char": ">u1", "char": ">i1",
    "unsigned_short": ">u2", "short": ">i2",
    "unsigned_int": ">u4", "int": ">i4",
    "unsigned_long": ">u8", "long": ">i8",
    "float": ">f4", "double": ">f8",
}


def _read_structured_points_vtk(path: Path) -> tuple[list[bytes], np.ndarray, str, str]:
    """Return ``(header_lines, volume_zyx, scalar_name, vtk_dtype)``.

    Supports legacy BINARY STRUCTURED_POINTS files. Has a fallback for files
    whose header advertises a wider scalar type than what was actually written
    (observed: header says ``unsigned_short`` but payload is 1 byte/voxel).
    """
    with open(path, "rb") as f:
        raw = f.read()

    lookup_match = re.search(rb"LOOKUP_TABLE\s+\S+\n", raw)
    if not lookup_match:
        raise ValueError("Could not find LOOKUP_TABLE line in VTK header.")
    header_bytes = raw[: lookup_match.end()]
    payload = raw[lookup_match.end():]
    header_text = header_bytes.decode("ascii", errors="replace")

    if "BINARY" not in header_text:
        raise ValueError("Only BINARY legacy VTK files are supported.")
    if "STRUCTURED_POINTS" not in header_text:
        raise ValueError("Only DATASET STRUCTURED_POINTS is supported.")

    dim_match = re.search(r"DIMENSIONS\s+(\d+)\s+(\d+)\s+(\d+)", header_text)
    if not dim_match:
        raise ValueError("Missing DIMENSIONS in header.")
    nx, ny, nz = (int(v) for v in dim_match.groups())

    scalars_match = re.search(r"SCALARS\s+(\S+)\s+(\S+)", header_text)
    if not scalars_match:
        raise ValueError("Missing SCALARS in header.")
    scalar_name, vtk_dtype = scalars_match.group(1), scalars_match.group(2)
    if vtk_dtype not in _VTK_NUMPY_DTYPES:
        raise ValueError(f"Unsupported scalar type: {vtk_dtype}")

    np_dtype = np.dtype(_VTK_NUMPY_DTYPES[vtk_dtype])
    n_voxels = nx * ny * nz
    expected = n_voxels * np_dtype.itemsize

    if len(payload) < expected:
        if len(payload) >= n_voxels and len(payload) % n_voxels == 0:
            actual_itemsize = len(payload) // n_voxels
            fallback = {1: "unsigned_char", 2: "unsigned_short", 4: "unsigned_int"}.get(actual_itemsize)
            if fallback is None:
                raise ValueError(f"Payload too small: have {len(payload)} bytes, need {expected}.")
            print(f"[warn] VTK header says {vtk_dtype} but payload is {actual_itemsize} byte(s)/voxel; "
                  f"reading as {fallback}.")
            vtk_dtype = fallback
            np_dtype = np.dtype(_VTK_NUMPY_DTYPES[vtk_dtype])
            expected = n_voxels * np_dtype.itemsize
        else:
            raise ValueError(f"Payload too small: have {len(payload)} bytes, need {expected}.")

    flat = np.frombuffer(payload[:expected], dtype=np_dtype)
    # VTK ordering: X fastest, then Y, then Z -> reshape (nz, ny, nx).
    return header_bytes.split(b"\n"), flat.reshape((nz, ny, nx)), scalar_name, vtk_dtype


def _write_structured_points_vtk(
    path: Path,
    header_lines: list[bytes],
    volume_zyx: np.ndarray,
    vtk_dtype: str,
) -> None:
    """Write a binary STRUCTURED_POINTS VTK, patching the SCALARS dtype line."""
    np_dtype = np.dtype(_VTK_NUMPY_DTYPES[vtk_dtype])
    out = np.ascontiguousarray(volume_zyx.astype(np_dtype, copy=False))
    fixed: list[bytes] = []
    for line in header_lines:
        if line.startswith(b"SCALARS"):
            parts = line.split()
            if len(parts) >= 3:
                parts[2] = vtk_dtype.encode("ascii")
                line = b" ".join(parts)
        fixed.append(line)
    with open(path, "wb") as f:
        f.write(b"\n".join(fixed))
        f.write(out.tobytes(order="C"))


# --- Mask alignment -----------------------------------------------------------
# The NRRD voxel grid produced by Slicer is not always in the same axis order
# as the legacy VTK volume; sometimes axes are also flipped. We brute-force
# every (perm, flips) pair and pick the one with the largest overlap against
# a reference mask (the GT lesion voxels).

def _reorient(mask: np.ndarray, perm: tuple[int, ...], flips: tuple[bool, ...]) -> np.ndarray:
    a = np.transpose(mask, perm)
    for axis, do in enumerate(flips):
        if do:
            a = np.flip(a, axis=axis)
    return a


def _best_orientation(
    mask: np.ndarray, target_shape: tuple[int, ...], reference_nz: np.ndarray
) -> tuple[int, tuple[int, ...], tuple[bool, ...]]:
    """Return ``(overlap, perm, flips)`` maximising overlap with ``reference_nz``."""
    best: tuple[int, tuple[int, ...], tuple[bool, ...]] | None = None
    for perm in permutations(range(mask.ndim)):
        a = np.transpose(mask, perm)
        if a.shape != target_shape:
            continue
        for flips in product((False, True), repeat=mask.ndim):
            b = a
            for axis, do in enumerate(flips):
                if do:
                    b = np.flip(b, axis=axis)
            overlap = int(np.logical_and(b, reference_nz).sum())
            if best is None or overlap > best[0]:
                best = (overlap, perm, flips)
    if best is None:
        raise ValueError(f"No permutation of mask shape {mask.shape} matches {target_shape}.")
    return best


def _shape_only_perm(mask_shape: tuple[int, ...], target_shape: tuple[int, ...]) -> tuple[int, ...]:
    for perm in permutations(range(len(mask_shape))):
        if tuple(mask_shape[i] for i in perm) == target_shape:
            return perm
    return tuple(range(len(mask_shape)))


def align_masks_to_volume(
    volume: np.ndarray,
    maybe_mask: np.ndarray,
    not_a_nodule_mask: np.ndarray,
    reference_nz: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], tuple[bool, ...], int]:
    """Return ``(maybe_aligned, nan_aligned, perm, flips, overlap)``.

    Uses ``reference_nz`` (defaults to ``volume != 0``) as the alignment target
    and picks the (perm, flips) that maximises overlap with whichever NRRD
    mask is non-empty. When both masks are empty, returns identity flips and
    any shape-matching permutation (overlap = 0).
    """
    if reference_nz is None:
        reference_nz = volume != 0

    if maybe_mask.any():
        overlap, perm, flips = _best_orientation(maybe_mask, volume.shape, reference_nz)
    elif not_a_nodule_mask.any():
        overlap, perm, flips = _best_orientation(not_a_nodule_mask, volume.shape, reference_nz)
    else:
        perm = _shape_only_perm(maybe_mask.shape, volume.shape)
        flips = (False,) * maybe_mask.ndim
        overlap = 0
    return (
        _reorient(maybe_mask, perm, flips),
        _reorient(not_a_nodule_mask, perm, flips),
        perm, flips, overlap,
    )


# --- Per-lesion report --------------------------------------------------------

def _classify(maybe_overlap: int, not_a_nodule_overlap: int, size: int) -> str:
    total = maybe_overlap + not_a_nodule_overlap
    if total == 0:
        return "kept"
    if total >= size:
        if maybe_overlap and not not_a_nodule_overlap:
            return "removed_maybe"
        if not_a_nodule_overlap and not maybe_overlap:
            return "removed_not_a_nodule"
        return "removed_mixed"
    if maybe_overlap and not not_a_nodule_overlap:
        return "partial_maybe"
    if not_a_nodule_overlap and not maybe_overlap:
        return "partial_not_a_nodule"
    return "partial_mixed"


def _lesion_reference(volume: np.ndarray, non_lesion_labels: Iterable[int]) -> np.ndarray:
    """Pick an alignment reference: lesion voxels (>= smallest lesion id) if
    any exist, else all non-zero voxels. Using only lesion voxels avoids
    over-counting alignment overlap from the dense airways/lung labels."""
    lesion_ids = (volume & LESION_LABEL_MASK).astype(np.int32)
    unique = np.unique(lesion_ids)
    lesion_only = [int(v) for v in unique if int(v) not in tuple(non_lesion_labels)]
    if lesion_only:
        return lesion_ids >= min(lesion_only)
    return volume != 0


def report_lesions(
    volume: np.ndarray,
    nrrd_path: Path,
    non_lesion_labels: tuple[int, ...] = NON_LESION_LABELS,
    case: str = "",
) -> tuple[list[dict], dict]:
    """Classify every GT lesion in ``volume`` against the NRRD drop masks.

    Returns ``(per_lesion_rows, summary)``. Each row carries the lesion id,
    its size in voxels, overlap counts with each NRRD mask, the outcome
    string, and the centroid (z, y, x). ``summary`` aggregates outcome counts.
    """
    maybe_mask, not_a_nodule_mask = extract_maybe_and_not_a_nodule_masks(nrrd_path)
    ref_nz = _lesion_reference(volume, non_lesion_labels)
    maybe_aligned, nan_aligned, *_ = align_masks_to_volume(
        volume, maybe_mask, not_a_nodule_mask, reference_nz=ref_nz,
    )

    lesion_ids = (volume & LESION_LABEL_MASK).astype(np.int32)
    lesion_values = [int(v) for v in np.unique(lesion_ids) if int(v) not in non_lesion_labels]
    n = len(lesion_values)

    summary = {
        "case": case, "total_lesions": n,
        "kept": 0, "removed_maybe": 0, "removed_not_a_nodule": 0, "removed_mixed": 0,
        "partial_maybe": 0, "partial_not_a_nodule": 0, "partial_mixed": 0,
        "removed_total": 0, "kept_after_filter": n,
    }
    if n == 0:
        return [], summary

    # Re-label so each lesion has a contiguous 1..N id (ndimage needs that).
    labels = np.zeros(volume.shape, dtype=np.int32)
    for new_id, scalar_value in enumerate(lesion_values, start=1):
        labels[lesion_ids == scalar_value] = new_id

    indices = np.arange(1, n + 1)
    sizes = ndimage.sum(np.ones_like(labels, dtype=np.int64), labels, index=indices).astype(int)
    maybe_overlaps = ndimage.sum(maybe_aligned.astype(np.int64), labels, index=indices).astype(int)
    nan_overlaps = ndimage.sum(nan_aligned.astype(np.int64), labels, index=indices).astype(int)
    centroids = ndimage.center_of_mass(labels > 0, labels, index=indices)

    rows: list[dict] = []
    for i in range(n):
        outcome = _classify(int(maybe_overlaps[i]), int(nan_overlaps[i]), int(sizes[i]))
        summary[outcome] += 1
        cz, cy, cx = (float(c) for c in centroids[i])
        rows.append({
            "case": case,
            "lesion_label": lesion_values[i],
            "size_voxels": int(sizes[i]),
            "maybe_overlap_voxels": int(maybe_overlaps[i]),
            "not_a_nodule_overlap_voxels": int(nan_overlaps[i]),
            "outcome": outcome,
            "removed": outcome.startswith("removed_"),
            "centroid_z": round(cz, 2),
            "centroid_y": round(cy, 2),
            "centroid_x": round(cx, 2),
        })

    summary["removed_total"] = summary["removed_maybe"] + summary["removed_not_a_nodule"] + summary["removed_mixed"]
    summary["kept_after_filter"] = n - summary["removed_total"]
    return rows, summary


def get_dropped_lesion_labels(
    volume: np.ndarray,
    nrrd_path: Path,
    non_lesion_labels: tuple[int, ...] = NON_LESION_LABELS,
) -> set[int]:
    """Set of GT lesion ids (0..127) fully covered by the NRRD drop masks.

    This is the only function the lesion benchmark needs.
    """
    rows, _ = report_lesions(volume, nrrd_path, non_lesion_labels)
    return {int(r["lesion_label"]) for r in rows if r["removed"]}


def drop_filtered_lesion_pairs(
    case_id: str,
    gt_seg: np.ndarray,
    gt_lesions: list,
    pred_lesions: list,
    nrrd_path: Path,
    dice_threshold: float,
    verbose: bool = True,
) -> tuple[list, list]:
    """Remove GT lesions fully covered by the NRRD ``maybe`` / ``not a nodule``
    masks, and the PRED lesions that a greedy Dice matcher pairs with them.

    Mirrors ``LesionDetEval._match_lesions_by_dice``: one-to-one pairs are
    accepted in descending Dice order while Dice exceeds ``dice_threshold``.
    Used by both standalone and unified benchmarks so the matching logic is
    not duplicated.
    """
    # Imported here to avoid a top-level circular dep with lesion_pair_metrics.
    from evo.lesion_detection.benchmark.lesion_pair_metrics import LesionPairMetrics

    if not nrrd_path.exists():
        if verbose:
            print(f"  [lesion-filter] case {case_id}: no NRRD at {nrrd_path}, skipping filter")
        return gt_lesions, pred_lesions

    try:
        dropped_gt_labels = get_dropped_lesion_labels(gt_seg, nrrd_path)
    except Exception as exc:  # noqa: BLE001
        if verbose:
            print(f"  [lesion-filter] case {case_id}: failed to read NRRD ({exc}); skipping filter")
        return gt_lesions, pred_lesions

    if not dropped_gt_labels:
        return gt_lesions, pred_lesions

    pairs = [
        LesionPairMetrics(pred_lesion=pred, gt_lesion=gt)
        for pred in pred_lesions
        for gt in gt_lesions
    ]
    matched_pred: set = set()
    matched_gt: set = set()
    gt_to_pred: dict = {}
    for pair in sorted(pairs, key=lambda x: x.dice, reverse=True):
        if pair.dice <= dice_threshold:
            break
        if pair.pred_lesion_label in matched_pred or pair.gt_lesion_label in matched_gt:
            continue
        matched_pred.add(pair.pred_lesion_label)
        matched_gt.add(pair.gt_lesion_label)
        gt_to_pred[pair.gt_lesion_label] = pair.pred_lesion_label

    dropped_pred_labels = {gt_to_pred[g] for g in dropped_gt_labels if g in gt_to_pred}
    kept_gt = [g for g in gt_lesions if g.label not in dropped_gt_labels]
    kept_pred = [p for p in pred_lesions if p.label not in dropped_pred_labels]

    if verbose:
        print(
            f"  [lesion-filter] case {case_id}: dropped GT labels {sorted(dropped_gt_labels)}; "
            f"matched PRED labels dropped: {sorted(dropped_pred_labels)} "
            f"(GT {len(gt_lesions)}\u2192{len(kept_gt)}, "
            f"PRED {len(pred_lesions)}\u2192{len(kept_pred)})"
        )
    return kept_gt, kept_pred


# --- Single-file filter -------------------------------------------------------

def filter_vtk_by_nrrd_masks(
    vtk_in: Path,
    nrrd_path: Path,
    vtk_out: Path,
    drop_maybe: bool = True,
    drop_not_a_nodule: bool = True,
    case: str = "",
) -> dict[str, object]:
    """Zero voxels covered by the requested masks and write a new VTK.

    Returns a dict of stats (voxels removed, alignment perm/flips, timing …)
    suitable for the batch CSV report.
    """
    t0 = time.time()
    header_lines, volume, _, vtk_dtype = _read_structured_points_vtk(vtk_in)
    maybe_mask, nan_mask = extract_maybe_and_not_a_nodule_masks(nrrd_path)
    maybe_aligned, nan_aligned, perm, flips, overlap = align_masks_to_volume(
        volume, maybe_mask, nan_mask,
    )

    drop = np.zeros(volume.shape, dtype=bool)
    if drop_maybe:
        drop |= maybe_aligned
    if drop_not_a_nodule:
        drop |= nan_aligned

    nonzero_before = int(np.count_nonzero(volume))
    removed = int(np.count_nonzero(volume[drop]))
    out = volume.copy()
    out[drop] = 0
    nonzero_after = int(np.count_nonzero(out))

    vtk_out.parent.mkdir(parents=True, exist_ok=True)
    _write_structured_points_vtk(vtk_out, header_lines, out, vtk_dtype)

    return {
        "case": case,
        "vtk_in": str(vtk_in),
        "nrrd": str(nrrd_path),
        "vtk_out": str(vtk_out),
        "perm": str(perm),
        "flips": str(flips),
        "maybe_overlap_voxels": overlap,
        "maybe_total_voxels": int(maybe_mask.sum()),
        "not_a_nodule_total_voxels": int(nan_mask.sum()),
        "gt_nonzero_before": nonzero_before,
        "voxels_removed": removed,
        "gt_nonzero_after": nonzero_after,
        "elapsed_sec": round(time.time() - t0, 2),
        "status": "ok",
    }


# --- Batch over an RSIP_BM Tunning folder -------------------------------------

def _resolve_cases(arg: str, gt_root: Path) -> list[str]:
    if arg.strip().lower() == "auto":
        return sorted(
            (p.name for p in gt_root.iterdir() if p.is_dir() and p.name.isdigit()),
            key=int,
        )
    return [c.strip() for c in arg.split(",") if c.strip()]


def batch_filter_cases(
    cases: list[str],
    gt_root: Path,
    nrrd_root: Path,
    drop_maybe: bool,
    drop_not_a_nodule: bool,
    out_suffix: str = DEFAULT_OUT_SUFFIX,
    overwrite: bool = False,
    gt_vtk_name: str = DEFAULT_GT_VTK_NAME,
    nrrd_relative: Path = DEFAULT_NRRD_RELATIVE,
) -> list[dict]:
    """Filter every case in ``cases``; return one row per case for CSV export."""
    rows: list[dict] = []
    for case in cases:
        vtk_in = gt_root / case / gt_vtk_name
        nrrd_in = nrrd_root / case / nrrd_relative
        vtk_out = vtk_in.with_name(vtk_in.stem + out_suffix)

        if not vtk_in.exists():
            print(f"[skip] case {case}: VTK not found at {vtk_in}")
            rows.append({"case": case, "status": "missing_vtk", "vtk_in": str(vtk_in)})
            continue
        if not nrrd_in.exists():
            print(f"[skip] case {case}: NRRD not found at {nrrd_in}")
            rows.append({"case": case, "status": "missing_nrrd", "nrrd": str(nrrd_in)})
            continue
        if vtk_out.exists() and not overwrite:
            print(f"[skip] case {case}: output exists ({vtk_out}). Use --overwrite to replace.")
            rows.append({"case": case, "status": "exists", "vtk_out": str(vtk_out)})
            continue

        try:
            info = filter_vtk_by_nrrd_masks(
                vtk_in, nrrd_in, vtk_out, drop_maybe, drop_not_a_nodule, case=case,
            )
        except Exception as exc:  # noqa: BLE001 - keep batch going
            print(f"[err ] case {case}: {exc}")
            rows.append({"case": case, "status": f"error: {exc}"})
            continue

        print(
            f"[ok  ] case {case}: removed {info['voxels_removed']} / "
            f"{info['gt_nonzero_before']} voxels "
            f"(maybe overlap {info['maybe_overlap_voxels']}/{info['maybe_total_voxels']}, "
            f"perm={info['perm']} flips={info['flips']}, {info['elapsed_sec']}s)"
        )
        rows.append(info)
    return rows


def _write_csv(rows: list[dict], path: Path) -> None:
    fieldnames = sorted({k for r in rows for k in r.keys()})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# --- CLI ----------------------------------------------------------------------

def _parse_drop(s: str) -> tuple[bool, bool]:
    drops = {x.strip().lower() for x in s.split(",") if x.strip()}
    return "maybe" in drops, "not_a_nodule" in drops


def _cmd_filter(args: argparse.Namespace) -> int:
    drop_maybe, drop_nan = _parse_drop(args.drop)
    info = filter_vtk_by_nrrd_masks(args.vtk_in, args.nrrd, args.vtk_out, drop_maybe, drop_nan)
    print(info)
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    _, volume, _, _ = _read_structured_points_vtk(args.vtk_in)
    rows, summary = report_lesions(volume, args.nrrd, case=args.case)
    if args.per_lesion_csv and rows:
        _write_csv(rows, args.per_lesion_csv)
        print(f"Per-lesion CSV: {args.per_lesion_csv}  ({len(rows)} rows)")
    print(summary)
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    drop_maybe, drop_nan = _parse_drop(args.drop)
    cases = _resolve_cases(args.cases, args.gt_root)
    rows = batch_filter_cases(
        cases, args.gt_root, args.nrrd_root,
        drop_maybe, drop_nan,
        out_suffix=args.out_suffix, overwrite=args.overwrite,
    )
    report_path = args.report or (args.gt_root / "filter_report.csv")
    _write_csv(rows, report_path)
    print(f"\nReport written to {report_path}")
    failures = [r for r in rows if r.get("status") not in ("ok", "exists")]
    return 1 if failures else 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("filter", help="Filter a single VTK by NRRD masks.")
    f.add_argument("vtk_in", type=Path)
    f.add_argument("nrrd", type=Path)
    f.add_argument("vtk_out", type=Path)
    f.add_argument("--drop", default="maybe,not_a_nodule",
                   help="Comma list of masks to drop. Allowed: maybe, not_a_nodule.")
    f.set_defaults(func=_cmd_filter)

    r = sub.add_parser("report", help="Report per-lesion overlap for a single case.")
    r.add_argument("vtk_in", type=Path)
    r.add_argument("nrrd", type=Path)
    r.add_argument("--case", default="")
    r.add_argument("--per-lesion-csv", type=Path, default=None)
    r.set_defaults(func=_cmd_report)

    b = sub.add_parser("batch", help="Filter every case in an RSIP_BM Tunning folder.")
    b.add_argument("--gt-root", type=Path, default=DEFAULT_GT_ROOT)
    b.add_argument("--nrrd-root", type=Path, default=DEFAULT_NRRD_ROOT)
    b.add_argument("--cases", default=",".join(DEFAULT_CASES),
                   help="Comma list of case ids. Use 'auto' to scan --gt-root for numeric folders.")
    b.add_argument("--drop", default="maybe,not_a_nodule")
    b.add_argument("--out-suffix", default=DEFAULT_OUT_SUFFIX)
    b.add_argument("--overwrite", action="store_true")
    b.add_argument("--report", type=Path, default=None,
                   help="Optional CSV path for per-case summary. Defaults to <gt-root>/filter_report.csv")
    b.set_defaults(func=_cmd_batch)

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
