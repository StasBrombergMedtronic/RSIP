import numpy as np
from typing import Tuple
from scipy.ndimage import binary_erosion, binary_closing, distance_transform_edt, generate_binary_structure, label


class MediastinumZoneBuilder:
    # 26-connectivity: voxels touching only by an edge or corner still belong to the same component.
    FULL_CONNECTIVITY_3D = generate_binary_structure(rank=3, connectivity=3)

    def __init__(self, max_gap_vox: float, horizontal_buffer_vox: float,
                 clean: bool = True, adaptive_mad_multiplier: float = 3.0):
        self.max_gap = float(max_gap_vox)
        self.horizontal_buffer_vox = float(horizontal_buffer_vox)
        self.clean = clean
        self.mad_multiplier = float(adaptive_mad_multiplier)

    @staticmethod
    def _extract_boundary(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
        mask = np.asarray(mask, dtype=bool)
        return mask & ~binary_erosion(mask, iterations=iterations)

    @staticmethod
    def _split_left_right_by_cc(pleura_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Split pleura mask into left/right by connected-component X-centroid."""
        labels, num_components = label(pleura_mask, MediastinumZoneBuilder.FULL_CONNECTIVITY_3D)
        assert num_components >= 2, f'Expected >=2 components in pleura mask, found {num_components}'
        sizes = np.bincount(labels.ravel())[1:]
        order = np.argsort(sizes)[::-1]

        if num_components > 2:
            total_volume = sizes.sum()
            extra_sizes = sizes[order[2:]]
            extra_pct = 100.0 * extra_sizes.sum() / total_volume
            print(f'  WARNING: found {num_components} connected components (expected 2). '
                  f'Extra CCs ({num_components - 2}) account for {extra_pct:.2f}% of total volume. '
                  f'Sizes: {extra_sizes.tolist()}')

        id1, id2 = int(order[0]) + 1, int(order[1]) + 1
        centroid1 = np.mean(np.argwhere(labels == id1), axis=0)
        centroid2 = np.mean(np.argwhere(labels == id2), axis=0)
        left_id, right_id = (id1, id2) if centroid1[2] < centroid2[2] else (id2, id1)
        return (labels == left_id), (labels == right_id)

    def _adaptive_gap_threshold(self, gaps: np.ndarray, ordered: np.ndarray) -> float:
        """Compute adaptive gap threshold using median absolute deviation."""
        ordered_gaps = gaps[ordered]
        median_gap = np.median(ordered_gaps)
        median_abs_dev = np.median(np.abs(ordered_gaps - median_gap))
        adaptive_thresh = median_gap + self.mad_multiplier * median_abs_dev if np.isfinite(self.mad_multiplier) else np.inf
        return min(adaptive_thresh, self.max_gap)

    @staticmethod
    def _compute_edges(boundary_left_slice: np.ndarray, boundary_right_slice: np.ndarray,
                       col_indices: np.ndarray, num_cols: int,
                       valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute innermost L/R column edges per row and validity (left < right)."""
        left_edge = np.where(boundary_left_slice, col_indices, -1).max(axis=1)
        right_edge = np.where(boundary_right_slice, col_indices, num_cols).min(axis=1)
        ordered = valid & (left_edge < right_edge)
        return left_edge, right_edge, ordered

    def _fill_accepted_rows(self, fill: np.ndarray, left_edge: np.ndarray,
                            right_edge: np.ndarray, ordered: np.ndarray,
                            col_indices: np.ndarray) -> None:
        """Apply adaptive gap filtering and write corridor spans into `fill` in place."""
        gaps = (right_edge - left_edge).astype(np.float64)
        thresh = self._adaptive_gap_threshold(gaps, ordered)
        accept = ordered & (gaps <= thresh)

        if accept.any():
            accepted_rows = np.flatnonzero(accept)
            fill[accepted_rows] = ((col_indices >= left_edge[accepted_rows, np.newaxis])
                                   & (col_indices <= right_edge[accepted_rows, np.newaxis]))

    def _compute_slice_fill(self, boundary_left_slice: np.ndarray,
                            boundary_right_slice: np.ndarray, num_cols: int) -> np.ndarray:
        """Fill the corridor between L/R boundaries for a single axial slice."""
        num_rows = boundary_left_slice.shape[0]
        fill = np.zeros((num_rows, num_cols), dtype=bool)
        col_indices = np.arange(num_cols, dtype=np.int32)[np.newaxis, :]

        valid = boundary_left_slice.any(axis=1) & boundary_right_slice.any(axis=1)
        if valid.any():
            left_edge, right_edge, ordered = self._compute_edges(
                boundary_left_slice, boundary_right_slice, col_indices, num_cols, valid)
            if ordered.any():
                self._fill_accepted_rows(fill, left_edge, right_edge, ordered, col_indices)

        return fill

    def _postprocess_zone(self, corridor_mask: np.ndarray) -> np.ndarray:
        if self.clean and corridor_mask.any():
            corridor_mask = binary_closing(corridor_mask, iterations=1)

        zone = np.zeros_like(corridor_mask, dtype=bool)
        if corridor_mask.any():
            distance = distance_transform_edt(~corridor_mask).astype(np.float32)
            zone = distance <= self.horizontal_buffer_vox

        return zone

    def process(self, pleura_mask: np.ndarray) -> np.ndarray:
        """Full pipeline: split L/R by connected components, then build inter-pleural zone."""
        left_vol, right_vol = self._split_left_right_by_cc(pleura_mask)

        num_slices, _, num_cols = left_vol.shape

        boundary_left = self._extract_boundary(left_vol)
        boundary_right = self._extract_boundary(right_vol)

        corridor_mask = np.zeros_like(left_vol, dtype=bool)
        for z in range(num_slices):
            corridor_mask[z] = self._compute_slice_fill(boundary_left[z], boundary_right[z], num_cols)

        corridor_mask &= ~(left_vol | right_vol)

        return self._postprocess_zone(corridor_mask)
