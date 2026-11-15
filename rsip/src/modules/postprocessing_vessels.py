from __future__ import annotations

import heapq
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage.filters import threshold_local

try:
    import cupy as cp
    import cupyx.scipy.ndimage as cndi
except Exception:  # pragma: no cover - CPU fallback covers non-CUDA environments.
    cp = None
    cndi = None


NEIGHBOR_OFFSETS_3D = tuple(
    sorted(
        (
            (dz, dy, dx, float(np.sqrt(dz * dz + dy * dy + dx * dx)))
            for dz in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if not (dz == 0 and dy == 0 and dx == 0)
        ),
        key=lambda item: (item[3], item[0], item[1], item[2]),
    )
)
_MIN_CUPY_CLOSING_VOXELS = 1_000_000
_MIN_CUPY_CC_FILTER_VOXELS = 1_000_000
_MIN_CUPY_EDT_VOXELS = 100_000
_MIN_CUPY_CT_GATE_VOXELS = 1_000_000
_ADAPTIVE_GATE_EROSION_ITERATIONS = 10


@dataclass(frozen=True)
class VesselCCReconnectConfig:
    """Configuration for final vessel connected-component reduction/reconnection.

    The first stage removes tiny vessel islands inside a closed lung ROI. The
    second stage optionally adds short bridges between surviving components when
    the candidate path is supported by local CT intensity.
    """

    enabled: bool = True
    # Remove connected components smaller than this voxel count before reconnecting.
    min_cc_size: int = 100
    # Number of 3x3x3 binary closing iterations used to fill holes in the lung ROI.
    lung_closing_iterations: int = 30
    # Local-threshold window size, in voxels, used to build the CT bridge gate.
    adaptive_block_size: int = 51
    # Constant subtracted from the local threshold. More negative values admit darker candidates.
    adaptive_c_value: float = -20.0
    # Percentile clipping range used before local-thresholding CT intensities.
    adaptive_window_percentiles: tuple[float, float] = (1.0, 99.5)
    # Absolute HU floor for candidate bridge voxels. None disables the floor.
    adaptive_min_hu: Optional[float] = -500.0
    # Maximum path length, in voxels, allowed for reconnecting two components.
    max_bridge_voxels: float = 10.0
    # Shrinks the inflated search mask by this many iterations after path search.
    inflation_shrink: int = 1
    # Maximum radius, in voxels, used while inflating endpoint search regions.
    max_inflation_radius: int = 6
    # Allow a candidate bridge whose endpoints fall in the same surviving component.
    allow_same_cc: bool = False
    # Path search backend. Currently "grid_dijkstra" is the supported production method.
    connection_method: str = "grid_dijkstra"


@dataclass(frozen=True)
class VesselCCReconnectResult:
    """Output of final vessel connected-component reduction/reconnection."""

    final_mask: np.ndarray
    added_bridge_mask: np.ndarray
    filtered_mask: np.ndarray
    ct_adaptive_gate: Optional[np.ndarray]
    stats: dict[str, Any] = field(default_factory=dict)


def reduce_and_reconnect_vessel_mask(
    vessel_mask: np.ndarray,
    lung_mask: np.ndarray,
    ct_img: Optional[np.ndarray],
    affine: Optional[np.ndarray],
    config: VesselCCReconnectConfig | None = None,
) -> VesselCCReconnectResult:
    """Remove small vessel islands and reconnect short, CT-supported gaps.

    The pipeline first validates the input masks, closes the lung ROI, and drops
    small vessel connected components inside that ROI. If CT data is available,
    it then builds an adaptive intensity gate and searches for short paths
    between nearby surviving components. Accepted paths are added to the filtered
    mask, and the returned stats describe both filtering and bridge creation.
    """
    total_started = time.perf_counter()
    cfg = config or VesselCCReconnectConfig()
    vessel_mask_3d = _as_3d_bool(vessel_mask, name="vessel_mask")
    lung_mask_3d = _as_3d_bool(lung_mask, name="lung_mask")
    if vessel_mask_3d.shape != lung_mask_3d.shape:
        raise ValueError(
            "Shape mismatch: "
            f"vessel_mask {vessel_mask_3d.shape}, lung_mask {lung_mask_3d.shape}"
        )
    if not np.any(lung_mask_3d):
        raise ValueError("Vessel reconnection requires a non-empty lung mask.")

    if not cfg.enabled:
        final = vessel_mask_3d.copy()
        return VesselCCReconnectResult(
            final_mask=final,
            added_bridge_mask=np.zeros_like(final, dtype=bool),
            filtered_mask=final,
            ct_adaptive_gate=None,
            stats={"enabled": False},
        )

    lung_roi = lung_mask_3d | vessel_mask_3d
    closing_started = time.perf_counter()
    lung_mask_closed = close_lung_mask(lung_roi, cfg.lung_closing_iterations)
    closing_seconds = time.perf_counter() - closing_started
    filtering_started = time.perf_counter()
    filter_result = _filter_vessel_mask_in_lung_cupy(
        vessel_mask=vessel_mask_3d,
        lung_mask=lung_mask_closed,
        min_cc_size=cfg.min_cc_size,
    )
    if filter_result is None:
        pred_lung_bin = vessel_mask_3d & lung_mask_closed
        filtered_mask, cc_after_filter, cc_before = _filter_small_connected_components_with_original_count(
            pred_lung_bin,
            min_cc_size=cfg.min_cc_size,
        )
    else:
        filtered_mask, cc_after_filter, cc_before = filter_result
    filtering_seconds = time.perf_counter() - filtering_started

    base_stats: dict[str, Any] = {
        "enabled": True,
        "vessel_cc_before_small_cc_filter": cc_before,
        "vessel_cc_after_small_cc_filter": int(cc_after_filter),
        "min_cc_size": int(cfg.min_cc_size),
        "lung_closing_iterations": int(cfg.lung_closing_iterations),
    }

    ct_3d = _as_optional_3d_float(ct_img)
    if ct_3d is None:
        final = filtered_mask
        return _fallback_result(final, filtered_mask, None, base_stats, "missing_ct")

    if ct_3d.shape != filtered_mask.shape:
        final = filtered_mask
        return _fallback_result(
            final,
            filtered_mask,
            None,
            base_stats,
            f"ct_shape_mismatch:{ct_3d.shape}",
        )

    affine_4x4 = _normalize_affine(affine)
    gate_started = time.perf_counter()
    try:
        ct_adaptive_gate = adaptive_threshold_ct_gate_3d(
            ct_img=ct_3d,
            lung_mask=lung_mask_closed,
            block_size=cfg.adaptive_block_size,
            c_value=cfg.adaptive_c_value,
            window_percentiles=cfg.adaptive_window_percentiles,
            min_hu=cfg.adaptive_min_hu,
        )
    except (RuntimeError, ValueError) as exc:
        final = filtered_mask
        return _fallback_result(
            final,
            filtered_mask,
            None,
            base_stats,
            f"ct_gate_failed:{exc}",
        )
    gate_seconds = time.perf_counter() - gate_started

    reconnect_started = time.perf_counter()
    final_mask, debug = reconnect_cc_gaps_ckdtree_3d(
        pred_seg_img=filtered_mask,
        lung_mask=lung_mask_closed,
        ct_adaptive_gate=ct_adaptive_gate,
        affine=affine_4x4,
        max_bridge_voxels=cfg.max_bridge_voxels,
        inflation_shrink=cfg.inflation_shrink,
        max_inflation_radius=cfg.max_inflation_radius,
        allow_same_cc=cfg.allow_same_cc,
        connection_method=cfg.connection_method,
    )
    reconnect_seconds = time.perf_counter() - reconnect_started
    reconnect_timing = debug['stats']['timing_seconds']
    logging.info(
        'Vessel reconnect inner timing: setup=%.2fs, candidates=%.2fs, '
        'path_search=%.2fs, finalization=%.2fs; total=%.2fs.',
        reconnect_timing['setup'], reconnect_timing['candidate_generation'],
        reconnect_timing['path_search'], reconnect_timing['finalization'],
        reconnect_timing['total'],
    )
    added_bridge_mask = final_mask & (~filtered_mask)
    cc_after_reconnect = (
        _count_connected_components(final_mask)
        if debug['stats']['bridge_voxels_added']
        else debug['stats']['connected_components_original']
    )
    stats = {
        **base_stats,
        **debug["stats"],
        "vessel_cc_after_reconnection": cc_after_reconnect,
        "ct_adaptive_gate_voxels": int(np.count_nonzero(ct_adaptive_gate)),
        "fallback_reason": None,
        "timing_seconds": {
            "lung_closing": closing_seconds,
            "small_cc_filter": filtering_seconds,
            "ct_adaptive_gate": gate_seconds,
            "reconnect": reconnect_seconds,
            "total": time.perf_counter() - total_started,
        },
    }
    logging.info(
        'Vessel reconnection timing: closing=%.2fs, filter=%.2fs, gate=%.2fs, '
        'reconnect=%.2fs, total=%.2fs; components=%d->%d, surfaces=%d, '
        'candidate_pairs=%d, candidates=%d, accepted=%d.',
        closing_seconds, filtering_seconds, gate_seconds, reconnect_seconds,
        stats['timing_seconds']['total'], cc_before, cc_after_filter,
        stats['surface_voxels'], stats['total_cross_surface_pairs'],
        stats['nearest_cc_pairs_tested'], stats['accepted_connections'],
    )
    return VesselCCReconnectResult(
        final_mask=final_mask.astype(bool, copy=False),
        added_bridge_mask=added_bridge_mask.astype(bool, copy=False),
        filtered_mask=filtered_mask.astype(bool, copy=False),
        ct_adaptive_gate=ct_adaptive_gate.astype(bool, copy=False),
        stats=stats,
    )


def filter_small_connected_components(
    mask: np.ndarray,
    min_cc_size: int,
    structure: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, int]:
    """Return a binary mask with connected components smaller than min_cc_size removed."""
    filtered_mask, filtered_count, _ = _filter_small_connected_components_with_original_count(
        mask,
        min_cc_size,
        structure,
    )
    return filtered_mask, filtered_count


def _filter_small_connected_components_with_original_count(
    mask: np.ndarray,
    min_cc_size: int,
    structure: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, int, int]:
    """Return filtered mask, filtered CC count, and original CC count."""
    mask_bool = _as_3d_bool(mask, name="mask")
    if structure is None:
        structure = np.ones((3, 3, 3), dtype=bool)

    cupy_result = _filter_small_connected_components_cupy(
        mask_bool,
        min_cc_size=int(min_cc_size),
        structure=structure,
    )
    if cupy_result is not None:
        return cupy_result

    labels, _ = nd.label(mask_bool, structure=structure)
    original_count = int(labels.max())
    if original_count == 0:
        return np.zeros_like(mask_bool, dtype=bool), 0, 0

    sizes = np.bincount(labels.ravel())
    keep = sizes >= int(min_cc_size)
    keep[0] = False
    filtered_mask = keep[labels]
    _, filtered_count = nd.label(filtered_mask, structure=structure)
    return filtered_mask.astype(bool, copy=False), int(filtered_count), original_count


def _filter_small_connected_components_cupy(
    mask: np.ndarray,
    min_cc_size: int,
    structure: np.ndarray,
) -> Optional[tuple[np.ndarray, int, int]]:
    """GPU connected-component filtering for large binary masks."""
    if cp is None or cndi is None or mask.size < _MIN_CUPY_CC_FILTER_VOXELS:
        return None

    try:
        return _filter_cupy_bool_mask(
            mask_gpu=cp.asarray(mask, dtype=cp.bool_),
            min_cc_size=int(min_cc_size),
            structure_gpu=cp.asarray(structure, dtype=cp.bool_),
            output_shape=mask.shape,
        )
    except Exception:
        return None


def _filter_vessel_mask_in_lung_cupy(
    vessel_mask: np.ndarray,
    lung_mask: np.ndarray,
    min_cc_size: int,
) -> Optional[tuple[np.ndarray, int, int]]:
    """GPU vessel-in-lung masking plus connected-component filtering."""
    if cp is None or cndi is None or vessel_mask.size < _MIN_CUPY_CC_FILTER_VOXELS:
        return None

    try:
        pred_lung_gpu = (
            cp.asarray(vessel_mask, dtype=cp.bool_)
            & cp.asarray(lung_mask, dtype=cp.bool_)
        )
        return _filter_cupy_bool_mask(
            mask_gpu=pred_lung_gpu,
            min_cc_size=int(min_cc_size),
            structure_gpu=cp.ones((3, 3, 3), dtype=cp.bool_),
            output_shape=vessel_mask.shape,
        )
    except Exception:
        return None


def _filter_cupy_bool_mask(
    mask_gpu: Any,
    min_cc_size: int,
    structure_gpu: Any,
    output_shape: tuple[int, ...],
) -> tuple[np.ndarray, int, int]:
    labels, original_count = cndi.label(mask_gpu, structure=structure_gpu)
    original_count_int = int(original_count)
    if original_count_int == 0:
        return np.zeros(output_shape, dtype=bool), 0, 0

    sizes = cp.bincount(labels.ravel(), minlength=original_count_int + 1)
    keep = sizes >= int(min_cc_size)
    keep[0] = False
    filtered_mask = keep[labels]
    filtered_count = int(cp.count_nonzero(keep[1:]).item())
    cp.cuda.Stream.null.synchronize()
    return (
        cp.asnumpy(filtered_mask).astype(bool, copy=False),
        filtered_count,
        original_count_int,
    )


def close_lung_mask(mask: np.ndarray, iterations: int) -> np.ndarray:
    """Close the lung mask before vessel CC reconnection."""
    mask_bool = _as_3d_bool(mask, name="lung_mask")
    if int(iterations) <= 0:
        return mask_bool.copy()

    cupy_closed = _close_lung_mask_cupy(mask_bool, int(iterations))
    if cupy_closed is not None:
        return cupy_closed

    # CPU fallback for small volumes or environments without CuPy. Use a
    # boundary-preserving closing: dilation sees outside-volume as background,
    # while erosion sees it as foreground so valid edge slices are not stripped.
    dilated = nd.binary_dilation(
        mask_bool,
        structure=np.ones((3, 3, 3), dtype=bool),
        iterations=int(iterations),
        border_value=0,
    )
    return nd.binary_erosion(
        dilated,
        structure=np.ones((3, 3, 3), dtype=bool),
        iterations=int(iterations),
        border_value=1,
    ).astype(bool, copy=False)


def _close_lung_mask_cupy(mask: np.ndarray, iterations: int) -> Optional[np.ndarray]:
    """GPU binary closing for large masks, with silent CPU fallback on failure."""
    if cp is None or cndi is None or mask.size < _MIN_CUPY_CLOSING_VOXELS:
        return None

    try:
        structure = cp.ones((3, 3, 3), dtype=cp.bool_)
        work = cp.asarray(mask, dtype=cp.bool_)
        for _ in range(iterations):
            work = cndi.binary_dilation(
                work, structure=structure, iterations=1, border_value=0)
        for _ in range(iterations):
            work = cndi.binary_erosion(
                work, structure=structure, iterations=1, border_value=1)
        cp.cuda.Stream.null.synchronize()
        return cp.asnumpy(work).astype(bool, copy=False)
    except Exception:
        return None


def adaptive_threshold_ct_gate_3d(
    ct_img: np.ndarray,
    lung_mask: np.ndarray,
    block_size: int = 51,
    c_value: float = -20.0,
    window_percentiles: Sequence[float] = (1.0, 99.5),
    min_hu: Optional[float] = -500.0,
) -> np.ndarray:
    """Build a per-slice adaptive CT gate constrained to the lung mask."""
    ct_3d = _as_3d_float(ct_img, name="ct_img")
    lung_mask_3d = _as_3d_bool(lung_mask, name="lung_mask")
    if ct_3d.shape != lung_mask_3d.shape:
        raise ValueError(
            f"Shape mismatch: ct_img {ct_3d.shape}, lung_mask {lung_mask_3d.shape}"
        )
    if block_size <= 1 or block_size % 2 == 0:
        raise ValueError("block_size must be an odd integer greater than 1.")

    lung_values = ct_3d[lung_mask_3d]
    if lung_values.size == 0:
        raise RuntimeError(
            "Cannot build CT adaptive gate from an empty lung mask.")

    window_low, window_high = np.percentile(
        lung_values, tuple(window_percentiles))
    scale = 255.0 / (float(window_high - window_low) + 1e-6)

    cupy_gate = _adaptive_threshold_ct_gate_cupy(
        ct_3d=ct_3d,
        lung_mask_3d=lung_mask_3d,
        block_size=int(block_size),
        c_value=float(c_value),
        window_low=float(window_low),
        scale=float(scale),
        min_hu=min_hu,
    )
    if cupy_gate is not None:
        return cupy_gate

    gate = np.zeros(ct_3d.shape, dtype=bool)
    for z in range(ct_3d.shape[0]):
        lung_slice = lung_mask_3d[z]
        if not lung_slice.any():
            continue

        eroded_lung_slice = nd.binary_erosion(
            lung_slice,
            structure=np.ones((3, 3), dtype=bool),
            border_value=0,
            iterations=_ADAPTIVE_GATE_EROSION_ITERATIONS,
        )
        ct_u8 = np.clip(
            (ct_3d[z].astype(np.float32, copy=False) -
             float(window_low)) * scale,
            0,
            255,
        ).astype(np.uint8)
        ct_u8[~eroded_lung_slice] = 0
        local_threshold = threshold_local(
            ct_u8,
            block_size=int(block_size),
            method="gaussian",
            offset=float(c_value),
            mode="constant",
            cval=0,
        )
        gate[z] = (ct_u8 > local_threshold) & lung_slice

    if min_hu is not None:
        gate &= ct_3d >= float(min_hu)
    gate &= lung_mask_3d
    return gate


def _adaptive_threshold_ct_gate_cupy(
    ct_3d: np.ndarray,
    lung_mask_3d: np.ndarray,
    block_size: int,
    c_value: float,
    window_low: float,
    scale: float,
    min_hu: Optional[float],
) -> Optional[np.ndarray]:
    """GPU equivalent of the per-slice skimage Gaussian adaptive CT gate."""
    if cp is None or cndi is None or ct_3d.size < _MIN_CUPY_CT_GATE_VOXELS:
        return None

    try:
        structure = cp.ones((1, 3, 3), dtype=cp.bool_)
        lung_gpu = cp.asarray(lung_mask_3d, dtype=cp.bool_)
        eroded_lung = lung_gpu
        for _ in range(_ADAPTIVE_GATE_EROSION_ITERATIONS):
            eroded_lung = cndi.binary_erosion(
                eroded_lung,
                structure=structure,
                iterations=1,
                border_value=0,
            )

        ct_gpu = cp.asarray(ct_3d, dtype=cp.float32)
        ct_u8 = cp.clip(
            (ct_gpu - float(window_low)) * float(scale),
            0,
            255,
        ).astype(cp.uint8)
        ct_u8 = cp.where(eroded_lung, ct_u8, cp.uint8(0))

        sigma_xy = (int(block_size) - 1) / 6.0
        ct_float = ct_u8.astype(cp.float64)
        local_threshold = cndi.gaussian_filter(
            ct_float,
            sigma=(0.0, float(sigma_xy), float(sigma_xy)),
            mode="constant",
            cval=0.0,
            truncate=4.0,
        ) - float(c_value)

        gate = (ct_float > local_threshold) & lung_gpu
        if min_hu is not None:
            gate &= ct_gpu >= float(min_hu)
        gate &= lung_gpu
        cp.cuda.Stream.null.synchronize()
        return cp.asnumpy(gate).astype(bool, copy=False)
    except Exception:
        return None


def reconnect_cc_gaps_ckdtree_3d(
    pred_seg_img: np.ndarray,
    lung_mask: np.ndarray,
    ct_adaptive_gate: np.ndarray,
    affine: np.ndarray,
    max_bridge_voxels: float = 10.0,
    inflation_shrink: int = 1,
    max_inflation_radius: int = 6,
    allow_same_cc: bool = False,
    connection_method: str = "grid_dijkstra",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reconnect nearby vessel CCs when the connecting path stays inside the CT gate."""
    total_started = time.perf_counter()
    pred_bin = _as_3d_bool(pred_seg_img, name="pred_seg_img")
    lung_mask_3d = _as_3d_bool(lung_mask, name="lung_mask")
    ct_gate = _as_3d_bool(ct_adaptive_gate, name="ct_adaptive_gate")
    if pred_bin.shape != lung_mask_3d.shape or pred_bin.shape != ct_gate.shape:
        raise ValueError(
            "Shape mismatch: "
            f"pred_seg_img {pred_bin.shape}, lung_mask {lung_mask_3d.shape}, "
            f"ct_adaptive_gate {ct_gate.shape}"
        )

    pred_bin = pred_bin & lung_mask_3d
    original_voxel_count = int(np.count_nonzero(pred_bin))
    cc_structure = np.ones((3, 3, 3), dtype=bool)
    cc_labels, nlab = nd.label(pred_bin, structure=cc_structure)
    component_slices = nd.find_objects(cc_labels)
    component_radius_cache: dict[int, float] = {}
    surface_mask = extract_surface_voxels_3d(pred_bin)
    surface_coords = np.argwhere(surface_mask)
    setup_seconds = time.perf_counter() - total_started

    voxel_sizes = affine_voxel_sizes(affine)
    representative_voxel_size_mm = float(np.mean(voxel_sizes))
    max_bridge_distance_mm = float(
        max_bridge_voxels * representative_voxel_size_mm)

    rejected = {
        "same_original_cc": 0,
        "already_connected": 0,
        "no_added_voxels": 0,
        "line_outside_adaptive_gate": 0,
        "line_outside_volume": 0,
        "no_grid_path": 0,
        "grid_path_too_long": 0,
    }
    accepted_connections: list[dict[str, Any]] = []
    tested_nearest_pairs = 0
    total_cross_surface_pairs = 0

    candidate_seconds = 0.0
    path_search_seconds = 0.0
    if nlab < 2 or surface_coords.shape[0] < 2:
        bridge_skel = np.zeros_like(pred_bin, dtype=bool)
        bridge_volume = np.zeros_like(pred_bin, dtype=bool)
    else:
        candidate_started = time.perf_counter()
        surface_labels = cc_labels[tuple(surface_coords.T)]
        surface_world = voxel_coords_to_world(surface_coords, affine)
        surface_tree = cKDTree(surface_world)
        query_pairs = surface_tree.query_pairs(
            r=max_bridge_distance_mm,
            output_type="ndarray",
        )
        if query_pairs.size == 0:
            query_pairs = np.empty((0, 2), dtype=np.int64)

        nearest_by_label: dict[int, tuple[float, int, int, int, int]] = {}
        query_pair_count = int(query_pairs.shape[0])
        chunk_size = 2_000_000
        for chunk_start in range(0, query_pair_count, chunk_size):
            pairs = query_pairs[chunk_start:chunk_start + chunk_size]
            labels_i = surface_labels[pairs[:, 0]]
            labels_j = surface_labels[pairs[:, 1]]
            cross_component_mask = labels_i != labels_j
            cross_count = int(np.count_nonzero(cross_component_mask))
            rejected["same_original_cc"] += int(pairs.shape[0] - cross_count)
            if cross_count == 0:
                continue

            cross_pairs = pairs[cross_component_mask]
            cross_labels_i = labels_i[cross_component_mask]
            cross_labels_j = labels_j[cross_component_mask]
            total_cross_surface_pairs += cross_count
            distances_mm = np.linalg.norm(
                surface_world[cross_pairs[:, 0]] -
                surface_world[cross_pairs[:, 1]],
                axis=1,
            )

            # Reduce in NumPy, retaining the first pair on distance ties and
            # the original label insertion order used by candidate deduplication.
            pair_labels = np.column_stack((cross_labels_i, cross_labels_j)).ravel()
            pair_distances = np.repeat(distances_mm, 2)
            minima = np.full(int(nlab) + 1, np.inf)
            np.minimum.at(minima, pair_labels, pair_distances)
            positions = np.arange(pair_labels.size)
            first = np.full(int(nlab) + 1, pair_labels.size, dtype=np.int64)
            best = first.copy()
            np.minimum.at(first, pair_labels, positions)
            is_best = pair_distances == minima[pair_labels]
            np.minimum.at(best, pair_labels[is_best], positions[is_best])
            present = np.flatnonzero(first < pair_labels.size)
            for label in present[np.argsort(first[present])]:
                position = int(best[label])
                pair_index, reverse = divmod(position, 2)
                pair = cross_pairs[pair_index]
                distance_mm = distances_mm[pair_index]
                label_i_raw = cross_labels_i[pair_index]
                label_j_raw = cross_labels_j[pair_index]
                i = int(pair[0])
                j = int(pair[1])
                label_i = int(label_i_raw)
                label_j = int(label_j_raw)
                distance = float(distance_mm)
                if reverse:
                    i, j = j, i
                    label_i, label_j = label_j, label_i
                candidate = (distance, i, j, label_i, label_j)
                if label_i not in nearest_by_label or distance < nearest_by_label[label_i][0]:
                    nearest_by_label[label_i] = candidate

        deduped_candidates: dict[
            tuple[tuple[int, int], tuple[tuple[int, int, int], tuple[int, int, int]]],
            tuple[float, int, int, int, int],
        ] = {}
        for distance_mm, i, j, label_i, label_j in nearest_by_label.values():
            p0 = tuple(int(v) for v in surface_coords[i])
            p1 = tuple(int(v) for v in surface_coords[j])
            label_pair = tuple(sorted((label_i, label_j)))
            point_pair = tuple(sorted((p0, p1)))
            key = (label_pair, point_pair)
            if key not in deduped_candidates or distance_mm < deduped_candidates[key][0]:
                deduped_candidates[key] = (distance_mm, i, j, label_i, label_j)

        candidates = sorted(
            deduped_candidates.values(),
            key=lambda item: (item[0], item[3], item[4], item[1], item[2]),
        )
        tested_nearest_pairs = len(candidates)
        candidate_seconds = time.perf_counter() - candidate_started

        bridge_skel = np.zeros_like(pred_bin, dtype=bool)
        bridge_volume = np.zeros_like(pred_bin, dtype=bool)
        dsu_parent = list(range(int(nlab) + 1))
        shape = np.asarray(pred_bin.shape, dtype=np.int64)
        path_search_started = time.perf_counter()
        for distance_mm, i, j, label_i, label_j in candidates:
            if (
                not allow_same_cc
                and _find_root(dsu_parent, label_i) == _find_root(dsu_parent, label_j)
            ):
                rejected["already_connected"] += 1
                continue

            p0 = surface_coords[i]
            p1 = surface_coords[j]
            if connection_method == "straight_line":
                path_coords = rasterize_straight_line_zyx(p0, p1)
            elif connection_method == "grid_dijkstra":
                lo = np.maximum(np.minimum(p0, p1) - int(max_bridge_voxels), 0)
                hi = np.minimum(np.maximum(p0, p1) + int(max_bridge_voxels) + 1, shape)
                region = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
                local_labels = cc_labels[region]
                passable_mask = (
                    ct_gate[region] | (local_labels == label_i) | (local_labels == label_j)
                ) & lung_mask_3d[region]
                path_coords = dijkstra_grid_path_between_masks(
                    passable_mask=passable_mask,
                    source_mask=surface_mask[region] & (local_labels == label_i),
                    target_mask=surface_mask[region] & (local_labels == label_j),
                    p0=p0 - lo,
                    p1=p1 - lo,
                    search_pad=int(max_bridge_voxels),
                )
                if path_coords is None:
                    rejected["no_grid_path"] += 1
                    continue
                path_coords += lo
            else:
                raise ValueError(
                    f"Unknown connection_method {connection_method}")

            if np.any(path_coords < 0) or np.any(path_coords >= shape):
                rejected["line_outside_volume"] += 1
                continue

            added_coords = path_coords[~pred_bin[tuple(path_coords.T)]]
            added_count = int(added_coords.shape[0])
            if not added_count:
                rejected["no_added_voxels"] += 1
                continue
            if connection_method == "grid_dijkstra" and added_count > int(max_bridge_voxels):
                rejected["grid_path_too_long"] += 1
                continue
            if not np.all(ct_gate[tuple(added_coords.T)]):
                rejected["line_outside_adaptive_gate"] += 1
                continue

            bridge_skel[tuple(added_coords.T)] = True
            radius_i = int(np.floor(_max_component_radius(
                cc_labels,
                component_slices,
                component_radius_cache,
                label_i,
            ))) - int(inflation_shrink)
            radius_j = int(np.floor(_max_component_radius(
                cc_labels,
                component_slices,
                component_radius_cache,
                label_j,
            ))) - int(inflation_shrink)
            radius_i = int(np.clip(radius_i, 0, int(max_inflation_radius)))
            radius_j = int(np.clip(radius_j, 0, int(max_inflation_radius)))
            add_swept_adaptive_tube(
                bridge_volume=bridge_volume,
                path_coords=path_coords,
                radius0=radius_i,
                radius1=radius_j,
                allowed_mask=ct_gate,
            )
            if label_i > 0 and label_j > 0:
                _union(dsu_parent, label_i, label_j)
            accepted_connections.append(
                {
                    "p0": tuple(int(v) for v in p0),
                    "p1": tuple(int(v) for v in p1),
                    "label_i": int(label_i),
                    "label_j": int(label_j),
                    "distance_mm": float(distance_mm),
                    "path_voxels": int(path_coords.shape[0]),
                    "added_line_voxels": added_count,
                    "source_radius_voxels": radius_i,
                    "target_radius_voxels": radius_j,
                }
            )
        path_search_seconds = time.perf_counter() - path_search_started

    if not bridge_volume.any():
        bridge_volume = bridge_skel.copy()
    if bridge_volume.any():
        bridge_volume &= lung_mask_3d
        candidate_final = (pred_bin | bridge_volume) & lung_mask_3d
        final_pred, bridge_island_voxels_removed = _keep_components_touching_original(
            candidate_final,
            pred_bin,
            cc_structure,
        )
        bridge_volume = final_pred & (~pred_bin)
        bridge_skel &= bridge_volume
        added_bridge_voxels = int(np.count_nonzero(bridge_volume))
        final_voxel_count = original_voxel_count + added_bridge_voxels
    else:
        # With no bridge, every component already touches the original mask.
        final_pred = pred_bin
        bridge_island_voxels_removed = 0
        added_bridge_voxels = 0
        final_voxel_count = original_voxel_count
    finalization_seconds = time.perf_counter() - total_started - setup_seconds - candidate_seconds - path_search_seconds
    stats = {
        "method": f"ckdtree_cc_{connection_method}",
        "connected_components_original": int(nlab),
        "surface_voxels": int(surface_coords.shape[0]),
        "voxel_sizes_mm": [float(v) for v in voxel_sizes],
        "representative_voxel_size_mm": representative_voxel_size_mm,
        "max_bridge_voxels": float(max_bridge_voxels),
        "max_bridge_distance_mm": max_bridge_distance_mm,
        "inflation_method": "adaptive_threshold_clipped_swept_ball",
        "inflation_shrink": int(inflation_shrink),
        "max_inflation_radius": int(max_inflation_radius),
        "total_cross_surface_pairs": int(total_cross_surface_pairs),
        "nearest_cc_pairs_tested": int(tested_nearest_pairs),
        "accepted_connections": int(len(accepted_connections)),
        "bridge_voxels_added": added_bridge_voxels,
        "bridge_island_voxels_removed": bridge_island_voxels_removed,
        "pred_voxels_before": original_voxel_count,
        "pred_voxels_after": final_voxel_count,
        "rejected": rejected,
        "timing_seconds": {
            "setup": setup_seconds,
            "candidate_generation": candidate_seconds,
            "path_search": path_search_seconds,
            "finalization": finalization_seconds,
            "total": time.perf_counter() - total_started,
        },
    }
    debug = {
        "cc_labels_original": cc_labels,
        "surface_mask": surface_mask,
        "bridges_skel": bridge_skel,
        "bridges_volume": bridge_volume,
        "accepted_connections": accepted_connections,
        "stats": stats,
    }
    return final_pred.astype(bool, copy=False), debug


def dijkstra_grid_path_between_masks(
    passable_mask: np.ndarray,
    source_mask: np.ndarray,
    target_mask: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    search_pad: int,
) -> Optional[np.ndarray]:
    passable = _as_3d_bool(passable_mask, name="passable_mask")
    source = _as_3d_bool(source_mask, name="source_mask")
    target = _as_3d_bool(target_mask, name="target_mask")
    shape = np.asarray(passable.shape, dtype=np.int64)
    p0 = np.asarray(p0, dtype=np.int64)
    p1 = np.asarray(p1, dtype=np.int64)
    lo = np.maximum(np.minimum(p0, p1) - int(search_pad), 0)
    hi = np.minimum(np.maximum(p0, p1) + int(search_pad) + 1, shape)
    slices = tuple(slice(int(lo[axis]), int(hi[axis])) for axis in range(3))
    local_passable = passable[slices].copy()
    local_source = source[slices]
    local_target = target[slices]
    local_passable |= local_source | local_target
    if not local_source.any() or not local_target.any():
        return None

    local_shape = local_passable.shape
    source_flats = np.flatnonzero(local_source.ravel())
    source_set = {int(flat) for flat in source_flats.tolist()}
    target_flat_mask = local_target.ravel()
    dist = np.full(local_shape, np.inf, dtype=np.float32)
    prev = np.full(int(np.prod(local_shape)), -1, dtype=np.int64)
    visited = np.zeros(local_shape, dtype=bool)
    heap: list[tuple[float, int]] = []
    for flat in source_flats:
        dist.flat[int(flat)] = 0.0
        heapq.heappush(heap, (0.0, int(flat)))

    target_flat = -1
    plane_size = local_shape[1] * local_shape[2]
    while heap:
        current_dist, current_flat = heapq.heappop(heap)
        if visited.flat[current_flat]:
            continue
        if target_flat_mask[current_flat]:
            target_flat = int(current_flat)
            break
        visited.flat[current_flat] = True
        z, remainder = divmod(current_flat, plane_size)
        y, x = divmod(remainder, local_shape[2])
        for dz, dy, dx, step_len in NEIGHBOR_OFFSETS_3D:
            nz = z + dz
            ny = y + dy
            nx = x + dx
            if (
                nz < 0
                or ny < 0
                or nx < 0
                or nz >= local_shape[0]
                or ny >= local_shape[1]
                or nx >= local_shape[2]
                or not local_passable[nz, ny, nx]
            ):
                continue
            neighbor_flat = nz * plane_size + ny * local_shape[2] + nx
            if visited.flat[neighbor_flat]:
                continue
            new_dist = current_dist + float(step_len)
            if new_dist < dist.flat[neighbor_flat]:
                dist.flat[neighbor_flat] = new_dist
                prev[neighbor_flat] = current_flat
                heapq.heappush(heap, (new_dist, neighbor_flat))

    if target_flat < 0:
        return None

    path_flats = []
    current_flat = target_flat
    while current_flat != -1:
        path_flats.append(current_flat)
        if current_flat in source_set:
            break
        current_flat = int(prev[current_flat])
    if not path_flats or path_flats[-1] not in source_set:
        return None

    path_flats.reverse()
    local_coords = np.column_stack(np.unravel_index(
        path_flats, local_shape)).astype(np.int64)
    return local_coords + lo


def add_swept_adaptive_tube(
    bridge_volume: np.ndarray,
    path_coords: np.ndarray,
    radius0: int,
    radius1: int,
    allowed_mask: np.ndarray,
) -> None:
    if path_coords.size == 0:
        return
    shape = np.asarray(bridge_volume.shape, dtype=np.int64)
    denom = max(path_coords.shape[0] - 1, 1)
    for idx, coord in enumerate(path_coords):
        alpha = idx / denom
        radius = max(int(round((1.0 - alpha) * radius0 + alpha * radius1)), 0)
        lo = np.maximum(coord - radius, 0)
        hi = np.minimum(coord + radius + 1, shape)
        slices = tuple(slice(int(lo[axis]), int(hi[axis]))
                       for axis in range(3))
        local_shape = tuple(int(hi[axis] - lo[axis]) for axis in range(3))
        zz, yy, xx = np.indices(local_shape)
        dz = zz + lo[0] - coord[0]
        dy = yy + lo[1] - coord[1]
        dx = xx + lo[2] - coord[2]
        local_ball = (dz * dz + dy * dy + dx * dx) <= radius * radius
        bridge_volume[slices] |= local_ball & allowed_mask[slices]


def _max_component_radius(
    cc_labels: np.ndarray,
    component_slices: list[tuple[slice, ...] | None],
    cache: dict[int, float],
    label_id: int,
) -> float:
    """Return exact max EDT radius for one connected component, computed lazily."""
    if label_id in cache:
        return cache[label_id]

    slice_index = int(label_id) - 1
    if slice_index < 0 or slice_index >= len(component_slices):
        cache[label_id] = 0.0
        return 0.0

    component_slice = component_slices[slice_index]
    if component_slice is None:
        cache[label_id] = 0.0
        return 0.0

    component_mask = cc_labels[component_slice] == label_id
    if not component_mask.any():
        cache[label_id] = 0.0
        return 0.0

    max_radius = _max_distance_transform_edt(component_mask)
    cache[label_id] = max_radius
    return max_radius


def _max_distance_transform_edt(mask: np.ndarray) -> float:
    """Return max EDT distance, using CuPy for large component bboxes when available."""
    if cp is not None and cndi is not None and mask.size >= _MIN_CUPY_EDT_VOXELS:
        try:
            dist = cndi.distance_transform_edt(
                cp.asarray(mask, dtype=cp.bool_))
            return float(cp.max(dist).item())
        except Exception:
            pass

    return float(nd.distance_transform_edt(mask).max())


def extract_surface_voxels_3d(mask: np.ndarray) -> np.ndarray:
    mask_bool = _as_3d_bool(mask, name="mask")
    eroded = nd.binary_erosion(
        mask_bool,
        structure=np.ones((3, 3, 3), dtype=bool),
        border_value=0,
    )
    return mask_bool & (~eroded)


def rasterize_straight_line_zyx(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    delta = p1 - p0
    steps = max(int(np.ceil(np.max(np.abs(delta)))) + 1, 2)
    samples = np.linspace(p0, p1, steps)
    rounded = np.rint(samples).astype(np.int64)

    unique_coords = []
    seen = set()
    for coord in rounded:
        key = tuple(int(v) for v in coord)
        if key not in seen:
            seen.add(key)
            unique_coords.append(key)
    return np.asarray(unique_coords, dtype=np.int64)


def affine_voxel_sizes(affine: np.ndarray) -> np.ndarray:
    affine_arr = np.asarray(affine, dtype=float)
    if affine_arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 affine, got {affine_arr.shape}")
    return np.linalg.norm(affine_arr[:3, :3], axis=0)


def voxel_coords_to_world(coords_zyx: np.ndarray, affine: np.ndarray) -> np.ndarray:
    coords_arr = np.asarray(coords_zyx, dtype=float)
    affine_arr = np.asarray(affine, dtype=float)
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 3:
        raise ValueError(f"Expected Nx3 z,y,x coords, got {coords_arr.shape}")
    if affine_arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 affine, got {affine_arr.shape}")
    return coords_arr @ affine_arr[:3, :3].T + affine_arr[:3, 3]


def _fallback_result(
    final_mask: np.ndarray,
    filtered_mask: np.ndarray,
    ct_adaptive_gate: Optional[np.ndarray],
    base_stats: dict[str, Any],
    reason: str,
) -> VesselCCReconnectResult:
    final = final_mask.astype(bool, copy=False)
    stats = {
        **base_stats,
        "vessel_cc_after_reconnection": _count_connected_components(final),
        "accepted_connections": 0,
        "bridge_voxels_added": 0,
        "ct_adaptive_gate_voxels": (
            int(np.count_nonzero(ct_adaptive_gate)
                ) if ct_adaptive_gate is not None else 0
        ),
        "fallback_reason": reason,
    }
    return VesselCCReconnectResult(
        final_mask=final,
        added_bridge_mask=np.zeros_like(final, dtype=bool),
        filtered_mask=filtered_mask.astype(bool, copy=False),
        ct_adaptive_gate=ct_adaptive_gate,
        stats=stats,
    )


def _keep_components_touching_original(
    candidate_mask: np.ndarray,
    original_mask: np.ndarray,
    structure: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Keep candidate CCs that touch the original prediction mask."""
    candidate_labels, candidate_nlab = nd.label(
        candidate_mask, structure=structure)
    touches_original = np.zeros(int(candidate_nlab) + 1, dtype=bool)
    touches_original[np.unique(candidate_labels[original_mask])] = True
    touches_original[0] = False
    final_mask = candidate_mask & touches_original[candidate_labels]
    removed_voxels = int(np.count_nonzero(candidate_mask & (~final_mask)))
    return final_mask.astype(bool, copy=False), removed_voxels


def _count_connected_components(mask: np.ndarray, structure: Optional[np.ndarray] = None) -> int:
    """Count 3D connected components."""
    mask_bool = _as_3d_bool(mask, name="mask")
    if structure is None:
        structure = np.ones((3, 3, 3), dtype=bool)

    return int(nd.label(mask_bool, structure=structure)[1])


def _as_3d_bool(mask: np.ndarray, *, name: str) -> np.ndarray:
    mask_np = np.asarray(mask).astype(bool, copy=False)
    if mask_np.ndim == 4 and mask_np.shape[0] == 1:
        mask_np = mask_np[0]
    if mask_np.ndim != 3:
        raise ValueError(
            f"Expected {name} to be 3D or [1, z, y, x], got {mask_np.shape}")
    return mask_np


def _as_3d_float(array: np.ndarray, *, name: str) -> np.ndarray:
    array_np = np.asarray(array, dtype=np.float32)
    if array_np.ndim == 4 and array_np.shape[0] == 1:
        array_np = array_np[0]
    if array_np.ndim != 3:
        raise ValueError(
            f"Expected {name} to be 3D or [1, z, y, x], got {array_np.shape}")
    return array_np


def _as_optional_3d_float(array: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if array is None:
        return None
    return _as_3d_float(array, name="ct_img")


def _normalize_affine(affine: Optional[np.ndarray]) -> np.ndarray:
    if affine is None:
        return np.eye(4, dtype=np.float64)
    affine_arr = np.asarray(affine, dtype=np.float64)
    if affine_arr.shape != (4, 4):
        return np.eye(4, dtype=np.float64)
    return affine_arr


def _find_root(parent: list[int], item: int) -> int:
    while parent[item] != item:
        parent[item] = parent[parent[item]]
        item = parent[item]
    return item


def _union(parent: list[int], a: int, b: int) -> None:
    root_a = _find_root(parent, a)
    root_b = _find_root(parent, b)
    if root_a != root_b:
        parent[max(root_a, root_b)] = min(root_a, root_b)


__all__ = [
    "VesselCCReconnectConfig",
    "VesselCCReconnectResult",
    "adaptive_threshold_ct_gate_3d",
    "close_lung_mask",
    "filter_small_connected_components",
    "reconnect_cc_gaps_ckdtree_3d",
    "reduce_and_reconnect_vessel_mask",
]
