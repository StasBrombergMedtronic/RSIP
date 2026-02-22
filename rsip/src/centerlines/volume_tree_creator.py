from rsip.src.centerlines.utils import (
    affine_to_voxel_sizes,
    circle_fit_on_slice,
    farthest_point_from_boundary,
    fast_distance_transform_edt,
    get_central_component,
    reslice_plane,
)
from rsip.src.centerlines.enums_and_configs import SliceCenteringMethod, SliceCenteringIntensity

from evo.skeleton_graph.volume_tree_node import VolumeTreeNode
from evo.skeleton_graph.volume_tree import VolumeTree
from evo.utils.run_interpolation_tree import bresenham_line_3d

import scipy.ndimage as ndi
import cv2
import numpy as np
import cupy as cp
from scipy.interpolate import splprep, splev
from scipy.interpolate import splrep

import math
import logging
from time import perf_counter


logger = logging.getLogger(__name__)
_NEIGHBOR_OFFSETS = tuple(
    (dy, dx, dz)
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    for dz in (-1, 0, 1)
)


class VolumeTreeCreator:
    def __init__(
        self,
        slice_centering_method: SliceCenteringMethod,
        split_tree_to_ccs: bool,
        slice_centering_intensity: SliceCenteringIntensity,
        min_path_len_for_target: int = 30,
        max_target_gap: float = 10,
    ):
        self.slice_centering_method = slice_centering_method
        self.split_tree_to_ccs = split_tree_to_ccs
        self.slice_centering_intensity = slice_centering_intensity
        self.min_path_len_for_target = min_path_len_for_target
        self.max_target_gap = max_target_gap
        self._use_parabolic_slice_recentering = True
        self._parabolic_subiters = 10
        self._parabolic_line_extent_factor = 1.1
        self._parabolic_step_cap_radius_fraction = 0.25
        self._parabolic_max_line_samples = 201
        self._parabolic_num_directions = 32
        self._parabolic_bright_only = True
        self.vtn_list = []
        try:
            self._gpu_enabled = cp.cuda.runtime.getDeviceCount() > 0
        except Exception:
            self._gpu_enabled = False


    def _parabolic_recenter_slice_xy_iterative(
        self,
        slice_img: np.ndarray,
        center_x: float,
        center_y: float,
        r: float,
        scale_factor: float,
    ) -> tuple[float, float, bool]:
        """
        Legacy iterative recentering by sampling random directions and fitting
        a quadratic profile per sub-iteration.
        """
        if (
            slice_img.ndim != 2
            or r <= 0
            or scale_factor <= 0
            or self._parabolic_subiters <= 0
        ):
            return float(center_x), float(center_y), False

        h, w = slice_img.shape
        if h <= 1 or w <= 1:
            return float(center_x), float(center_y), False

        half_len_px = self._parabolic_line_extent_factor * r * scale_factor
        if half_len_px <= 0:
            return float(center_x), float(center_y), False

        n_samples = max(9, int(2.2 * r * scale_factor))
        n_samples = min(n_samples, self._parabolic_max_line_samples)
        if n_samples < 3:
            return float(center_x), float(center_y), False

        t_values = np.linspace(
            -half_len_px, half_len_px, n_samples, dtype=np.float32
        )
        scan_2d = slice_img.astype(np.float32, copy=False)
        step_cap = self._parabolic_step_cap_radius_fraction * r * scale_factor

        x = float(center_x)
        y = float(center_y)
        updated = False

        for _ in range(self._parabolic_subiters):
            theta = float(np.random.uniform(0.0, 2.0 * np.pi))
            ux = math.cos(theta)
            uy = math.sin(theta)

            line_x = x + ux * t_values
            line_y = y + uy * t_values

            try:
                intensities = ndi.map_coordinates(
                    scan_2d,
                    [line_y, line_x],
                    order=1,
                    mode="nearest",
                )
            except Exception:
                continue

            if (
                intensities is None
                or intensities.shape[0] != n_samples
                or not np.all(np.isfinite(intensities))
            ):
                continue

            try:
                a, b, _ = np.polyfit(t_values, intensities, deg=2)
            except (np.linalg.LinAlgError, ValueError, TypeError):
                continue

            if not (np.isfinite(a) and np.isfinite(b)) or a >= 0:
                continue

            t_vertex = -b / (2.0 * a)
            if not np.isfinite(t_vertex):
                continue
            t_vertex = float(np.clip(t_vertex, -half_len_px, half_len_px))

            proposed_x = x + ux * t_vertex
            proposed_y = y + uy * t_vertex

            dx = proposed_x - x
            dy = proposed_y - y
            dist = math.hypot(dx, dy)
            if step_cap > 0 and dist > step_cap and dist > 0:
                ratio = step_cap / dist
                proposed_x = x + dx * ratio
                proposed_y = y + dy * ratio

            x = float(np.clip(proposed_x, 0.0, float(w - 1)))
            y = float(np.clip(proposed_y, 0.0, float(h - 1)))
            updated = True

        return x, y, updated

    def _reslice_scan_and_seg(
        self,
        coord: tuple[float, float, float],
        scan: np.ndarray | cp.ndarray,
        tube_seg: np.ndarray | cp.ndarray,
        ortho1: np.ndarray,
        ortho2: np.ndarray,
        r: float,
        resolution_factor: float,
        scale_factor: float,
    ) -> tuple[np.ndarray | cp.ndarray, np.ndarray | cp.ndarray]:
        use_cupy = self._gpu_enabled or isinstance(scan, cp.ndarray) or isinstance(tube_seg, cp.ndarray)
        xp = cp if use_cupy else np
        slice_size = (
            r * resolution_factor * scale_factor,
            r * resolution_factor * scale_factor,
        )
        coord_arr = xp.asarray(coord, dtype=xp.float32)
        ortho1_arr = xp.asarray(ortho1, dtype=xp.float32)
        ortho2_arr = xp.asarray(ortho2, dtype=xp.float32)
        scan_arr = xp.asarray(scan)
        tube_seg_arr = xp.asarray(tube_seg)
        resliced_scan = reslice_plane(
            scan_arr,
            coord_arr,
            ortho1_arr,
            ortho2_arr,
            slice_size=slice_size,
            spacing=1.0 / scale_factor,
        )
        reslices_seg = reslice_plane(
            tube_seg_arr,
            coord_arr,
            ortho1_arr,
            ortho2_arr,
            slice_size=slice_size,
            spacing=1.0 / scale_factor,
        )
        return resliced_scan, reslices_seg

    def _should_use_parabolic_recentering(self) -> bool:
        return self._use_parabolic_slice_recentering and (
            not self._parabolic_bright_only
            or self.slice_centering_intensity == SliceCenteringIntensity.BRIGHT
        )

    def _apply_parabolic_recentering_pre_step(
        self,
        coord: tuple[float, float, float],
        r: float,
        scan: np.ndarray | cp.ndarray,
        tube_seg: np.ndarray | cp.ndarray,
        ortho1: np.ndarray | cp.ndarray,
        ortho2: np.ndarray | cp.ndarray,
        scale_factor: float,
        resolution_factor: float,
        resliced_scan: np.ndarray | cp.ndarray,
        reslices_seg: np.ndarray | cp.ndarray,
    ) -> tuple[tuple[float, float, float], np.ndarray | cp.ndarray, np.ndarray | cp.ndarray]:
        if not self._should_use_parabolic_recentering() or r >= 8:
            return coord, resliced_scan, reslices_seg

        resliced_scan_np = cp.asnumpy(resliced_scan) if isinstance(resliced_scan, cp.ndarray) else resliced_scan
        ortho1_np = cp.asnumpy(ortho1) if isinstance(ortho1, cp.ndarray) else np.asarray(ortho1)
        ortho2_np = cp.asnumpy(ortho2) if isinstance(ortho2, cp.ndarray) else np.asarray(ortho2)

        recenter_x, recenter_y, recentered = self._parabolic_recenter_slice_xy_iterative(
            resliced_scan_np,
            center_x=resliced_scan_np.shape[1] / 2.0,
            center_y=resliced_scan_np.shape[0] / 2.0,
            r=r,
            scale_factor=scale_factor,
        )
        if not recentered:
            return coord, resliced_scan, reslices_seg

        offset_ortho1 = (recenter_x - resliced_scan_np.shape[1] / 2.0) / scale_factor
        offset_ortho2 = (recenter_y - resliced_scan_np.shape[0] / 2.0) / scale_factor
        shifted_coord = (
            np.array(coord, dtype=np.float32)
            + ortho1_np * offset_ortho1
            + ortho2_np * offset_ortho2
        )
        shifted_coord_tuple = (
            float(shifted_coord[0]),
            float(shifted_coord[1]),
            float(shifted_coord[2]),
        )
        resliced_scan, reslices_seg = self._reslice_scan_and_seg(
            shifted_coord_tuple,
            scan,
            tube_seg,
            ortho1,
            ortho2,
            r,
            resolution_factor,
            scale_factor,
        )
        return shifted_coord_tuple, resliced_scan, reslices_seg

    def _trace_paths(
        self, travel_time: np.ndarray, endpoints: np.ndarray, target_map: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Performs gradient descent on the travel-time map from endpoints toward targets.
        """

        endpoints[~np.isfinite(travel_time)] = 0
        travel_time_filled = travel_time.copy()
        travel_time_filled[np.isnan(travel_time_filled)] = np.inf

        path_img = target_map.astype(np.uint8)

        guard_enabled = (
            self.min_path_len_for_target > 0
            and self.max_target_gap > 0
            and np.any(target_map)
        )
        dist_to_target = None
        if guard_enabled:
            dist_to_target = fast_distance_transform_edt(~(target_map > 0))

        endpoint_indices = np.argwhere(endpoints)
        path_img_from_prev_endpoints = np.zeros_like(path_img, dtype=np.uint8)
        parent_img = np.zeros(travel_time_filled.shape + (3,), dtype=np.int16)

        tt = travel_time_filled
        path = path_img
        prev_paths = path_img_from_prev_endpoints
        parents = parent_img
        targets = target_map
        H, W, D = tt.shape
        neighbor_offsets = _NEIGHBOR_OFFSETS
        prev_paths_initialized = False

        for yxz in endpoint_indices:
            current = [int(yxz[0]), int(yxz[1]), int(yxz[2])]
            prev = None
            visited = []
            stuck = False
            while True:
                if prev is not None:
                    parents[prev[0], prev[1], prev[2]] = current
                cy, cx, cz = current[0], current[1], current[2]
                if path[cy, cx, cz] == 1:
                    break
                val = tt[cy, cx, cz]
                if not math.isfinite(val):
                    break
                path[cy, cx, cz] = 1
                visited.append((cy, cx, cz))
                if targets[cy, cx, cz]:
                    break
                if cy == 0 or cx == 0 or cz == 0:
                    break

                interior = (
                    cy > 0 and cy < H - 1
                    and cx > 0 and cx < W - 1
                    and cz > 0 and cz < D - 1
                )
                base_min = None
                has_prev = False
                min_val = None
                min_offset = (0, 0, 0)
                center_val = None

                if interior:
                    for dy, dx, dz in neighbor_offsets:
                        ny = cy + dy
                        nx = cx + dx
                        nz = cz + dz
                        v = tt[ny, nx, nz]
                        if base_min is None or v < base_min:
                            base_min = v
                        if prev_paths[ny, nx, nz] == 1:
                            has_prev = True

                    biased_val = base_min / 2.0 if has_prev else None
                    for dy, dx, dz in neighbor_offsets:
                        ny = cy + dy
                        nx = cx + dx
                        nz = cz + dz
                        v = tt[ny, nx, nz]
                        if has_prev and prev_paths[ny, nx, nz] == 1:
                            v = biased_val
                            tt[ny, nx, nz] = biased_val
                        if min_val is None or v < min_val:
                            min_val = v
                            min_offset = (dy, dx, dz)
                        if dy == 0 and dx == 0 and dz == 0:
                            center_val = v
                else:
                    for dy, dx, dz in neighbor_offsets:
                        ny = cy + dy
                        nx = cx + dx
                        nz = cz + dz
                        if ny < 0 or ny >= H or nx < 0 or nx >= W or nz < 0 or nz >= D:
                            continue
                        v = tt[ny, nx, nz]
                        if base_min is None or v < base_min:
                            base_min = v
                        if prev_paths[ny, nx, nz] == 1:
                            has_prev = True

                    biased_val = base_min / 2.0 if has_prev else None
                    for dy, dx, dz in neighbor_offsets:
                        ny = cy + dy
                        nx = cx + dx
                        nz = cz + dz
                        if ny < 0 or ny >= H or nx < 0 or nx >= W or nz < 0 or nz >= D:
                            continue
                        v = tt[ny, nx, nz]
                        if has_prev and prev_paths[ny, nx, nz] == 1:
                            v = biased_val
                            tt[ny, nx, nz] = biased_val
                        if min_val is None or v < min_val:
                            min_val = v
                            min_offset = (dy, dx, dz)
                        if dy == 0 and dx == 0 and dz == 0:
                            center_val = v

                if min_val == center_val:
                    stuck = True
                    break
                if min_offset == (0, 0, 0):
                    stuck = True
                    break
                prev = current.copy()
                current[0] += min_offset[0]
                current[1] += min_offset[1]
                current[2] += min_offset[2]
            # Promote long stalled paths that end near the target map.
            if (
                guard_enabled
                and stuck
                and visited
                and len(visited) >= self.min_path_len_for_target
            ):
                end_y, end_x, end_z = visited[-1]
                if dist_to_target[end_y, end_x, end_z] <= self.max_target_gap:
                    targets[end_y, end_x, end_z] = True
                    dist_to_target[end_y, end_x, end_z] = 0
                    path[end_y, end_x, end_z] = 1
            if not prev_paths_initialized:
                prev_paths[path > 0] = 1
                prev_paths_initialized = True
            elif visited:
                visited_arr = np.asarray(visited, dtype=np.intp)
                prev_paths[
                    visited_arr[:, 0], visited_arr[:, 1], visited_arr[:, 2]
                ] = 1

        return path_img, parent_img

    def _refine_pos_and_radius(
        self,
        coord: tuple[int, int, int],
        r: float,
        parent_coords: tuple[int, int, int],
        tube_seg: np.ndarray | cp.ndarray,
        scan: np.ndarray | cp.ndarray,
        affine: np.ndarray,
    ) -> tuple[tuple[int, int, int], float] | None:

        if r > 5.5:
            return coord, r

        path_dir = np.array(coord) - np.array(parent_coords)
        path_dir = path_dir / np.linalg.norm(path_dir)

        # get two orthogonal vectors to path_dir
        if abs(path_dir[0]) < abs(path_dir[1]) and abs(path_dir[0]) < abs(path_dir[2]):
            temp_vec = np.array([1, 0, 0])
        elif abs(path_dir[1]) < abs(path_dir[2]):
            temp_vec = np.array([0, 1, 0])
        else:
            temp_vec = np.array([0, 0, 1])
        ortho1 = np.cross(path_dir, temp_vec)
        ortho1 = ortho1 / np.linalg.norm(ortho1)
        ortho2 = np.cross(path_dir, ortho1)
        ortho2 = ortho2 / np.linalg.norm(ortho2)

        if r < 0.5:
            r = 0.5
        # print(r)
        # get resliced image in the plane defined by ortho1 and ortho2
        scale_factor = 30.0
        # if scale_factor > 30.0:
        #    scale_factor = 30.0

        #
        # if r>2.0:
        #     scale_factor = 10.0
        # else:
        #     scale_factor = 30.0
        resolution_factor = 5.0
        resliced_scan, reslices_seg = self._reslice_scan_and_seg(
            coord,
            scan,
            tube_seg,
            ortho1,
            ortho2,
            r,
            resolution_factor,
            scale_factor,
        )
        coord, resliced_scan, reslices_seg = self._apply_parabolic_recentering_pre_step(
            coord=coord,
            r=r,
            scan=scan,
            tube_seg=tube_seg,
            ortho1=ortho1,
            ortho2=ortho2,
            scale_factor=scale_factor,
            resolution_factor=resolution_factor,
            resliced_scan=resliced_scan,
            reslices_seg=reslices_seg,
        )

        if isinstance(reslices_seg, cp.ndarray):
            reslices_seg = (reslices_seg > 0.5).astype(cp.int32)
        else:
            reslices_seg = (reslices_seg > 0.5).astype(np.int32)

        voxel_size = affine_to_voxel_sizes(affine)
        ortho1_len = np.linalg.norm(ortho1 * voxel_size)
        ortho2_len = np.linalg.norm(ortho2 * voxel_size)

        if self.slice_centering_method == SliceCenteringMethod.ONLY_CENTRAL_COMPONENT:
            reslices_seg = get_central_component(reslices_seg)

        # check if seg is close to be a circle

        # print(r)
        new_x = None
        new_y = None
        new_r = None

        if r < 8:
            reslices_seg_np = cp.asnumpy(reslices_seg) if isinstance(reslices_seg, cp.ndarray) else reslices_seg
            resliced_scan_np = cp.asnumpy(resliced_scan) if isinstance(resliced_scan, cp.ndarray) else resliced_scan
            reslices_seg_mm = cv2.resize(
                reslices_seg_np, None, fx=ortho1_len, fy=ortho2_len, interpolation=cv2.INTER_NEAREST)
            resliced_scan_mm = cv2.resize(resliced_scan_np, None, fx=ortho1_len, fy=ortho2_len,
                                          interpolation=cv2.INTER_NEAREST)

            (new_y_slice, new_x_slice), new_r_slice, thr_img = circle_fit_on_slice(
                resliced_scan_mm, reslices_seg_mm, dark_circles=self.slice_centering_intensity == SliceCenteringIntensity.DARK)
            thr_img = (thr_img > 0.5).astype('uint8')
            dice = 2*np.sum(reslices_seg_mm*thr_img) / \
                (np.sum(thr_img)+np.sum(reslices_seg_mm))

            # dice threshold should be adaptive based on radius. 0.4 for r<1 to 0.8 for r=2
            adaptive_dice_threshold = 0.1 + (r - 1.0) * (0.7 / (2.0 - 1.0))
            adaptive_dice_threshold = max(
                min(adaptive_dice_threshold, 0.8), 0.1)

            if dice > adaptive_dice_threshold:
                new_x = new_x_slice
                new_y = new_y_slice
                new_r = new_r_slice
                new_x = new_x / (ortho1_len)
                new_y = new_y / (ortho2_len)
                new_r = new_r / scale_factor
            else:
                (new_y, new_x), new_r, dist_mm = farthest_point_from_boundary(
                    reslices_seg, pixel_spacing=(ortho2_len/scale_factor, ortho1_len/scale_factor))

            #
            # if (abs(new_x * ortho1_len - reslices_seg_mm.shape[1] // 2) > r * scale_factor or
            #     abs(new_y * ortho2_len - reslices_seg_mm.shape[0] // 2) > r * scale_factor or
            #     abs(new_r - r) > r*0.5):
            #     new_y = reslices_seg.shape[1] // 2
            #     new_x = reslices_seg.shape[0] // 2
            #     new_r = r

            if abs(new_x-reslices_seg.shape[1]//2) > r*scale_factor*2 or abs(new_y - reslices_seg.shape[0]//2) > r*scale_factor*2 or abs(new_r-r) > r:
                new_y = reslices_seg.shape[1] // 2
                new_x = reslices_seg.shape[0] // 2
                new_r = r

            # circularity_score_value = circularity_score(reslices_seg_mm)
            circularity_score_value = 1.0

            # print(circularity_score_value)

            if circularity_score_value < 0.8:
                new_y = reslices_seg.shape[1] // 2
                new_x = reslices_seg.shape[0] // 2
                new_r = r

        # fix coord and radius due to sampling of resliced image
        if new_x is not None and new_r is not None:
            # convert new_x, new_y to 3D coord
            offset_ortho1 = (new_x - reslices_seg.shape[1] // 2) / scale_factor
            offset_ortho2 = (new_y - reslices_seg.shape[0] // 2) / scale_factor
            new_coord = np.array(coord) + ortho1 * \
                offset_ortho1 + ortho2 * offset_ortho2
            new_y, new_x, new_z = new_coord
            # new_r = dist_from_boundary[int(round(new_y)), int(round(new_x)), int(round(new_z))]
            # new_r = new_r / scale_factor
            # convert radius to mm by
            return (new_y+0.5, new_x+0.5, new_z+0.5), new_r
        return coord, r

    def _dfs(self, parent_vtn, coord, children_dict, radii_map, endpoints, width, depth):
        '''
        Depth-First Search to find all paths from origins to endpoints.
        Each stored node contains a coordinate and a radii in this coordinate.
        The paths are ordered from the origin towards the endpoints.
        '''
        y, x, z = coord

        # if reached an endpoint - save the path
        if endpoints[y, x, z]:
            return

        children = children_dict.get((y * width + x) * depth + z)
        if children is None:
            return

        r = radii_map[y, x, z]
        if r < 0:
            print('negative radius!')
        vtn = VolumeTreeNode(ind=len(self.vtn_list), zyx_vox=(
            y, x, z), radius=r, parent=parent_vtn)
        self.vtn_list.append(vtn)

        if len(children) < 2:
            vtn.zyx_vox, vtn.radius = coord, r
            # vtn.zyx_vox = tuple(
            #    c+0.5 for c, d in zip(vtn.zyx_vox, affine_to_voxel_sizes(affine)))
            zyx = np.array(vtn.zyx_vox).astype('int')
            self.refined_path_img[zyx[0], zyx[1], zyx[2]] = vtn.radius

        # recurse into children
        for child in children:
            self._dfs(vtn, child, children_dict, radii_map,
                      endpoints, width, depth)

    def _to_volume_tree(self, path_img, parent_img, origins, endpoints, radii_map, affine) -> list[VolumeTree]:
        """
        Perform DFS traversal from origins to endpoints in a 3D routes map.
        It uses routes_map, parent_map, radii_map, origins, and endpoints attributes of the class to compute paths from
        the roots to the endpoints using DFS. The volume_tree_nodes are created during the traversal.

        Returns:
            list of paths, where each path is a list of tuples (y,x,z,radius)
        """
        H, W, D = path_img.shape

        # ---- Precompute children adjacency ----
        children_dict = {}
        relevant_mask = (path_img > 0) | (origins > 0) | (endpoints > 0)
        relevant_coords = np.argwhere(relevant_mask)

        for y, x, z in relevant_coords:
            y = int(y)
            x = int(x)
            z = int(z)
            py, px, pz = parent_img[y, x, z]
            py = int(py)
            px = int(px)
            pz = int(pz)
            if py < 0 or py >= H or px < 0 or px >= W or pz < 0 or pz >= D:
                continue
            if py == y and px == x and pz == z:
                continue  # no parent
            if endpoints[py, px, pz]:
                continue  # parent is endpoint - stop
            if px == 0 and py == 0 and pz == 0:
                continue  # invalid parent
            if not relevant_mask[py, px, pz]:
                raise ValueError(
                    f'Parent {py, px, pz} of {y, x, z} is not in routes_map, origins or endpoints')
            parent_key = (py * W + px) * D + pz
            children_dict.setdefault(parent_key, []).append((y, x, z))

        origins_filtered = (origins > 0) & (path_img > 0)

        if self.split_tree_to_ccs:
            labeled_origin, num = ndi.label(
                origins_filtered, structure=np.ones((3, 3, 3)))
        else:
            labeled_origin = origins_filtered.astype('int')
            num = 1

        # save_nifti_np(labeled_origin, affine, None, "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/labeled_origin.nii.gz")

        volume_trees = []
        self.branches_path_img = np.zeros_like(path_img, dtype=np.float32)
        self.branches_origins_img = np.zeros_like(path_img, dtype=np.float32)
        shape = np.array(path_img.shape)
        voxel_size = affine_to_voxel_sizes(affine)

        for component_ind in range(1, num+1):
            origin = labeled_origin == component_ind
            origin_coords = np.argwhere(origin)
            if origin_coords.size == 0:
                continue

            # ---- Launch DFS from each origin ----
            origins_center = np.mean(origin_coords, axis=0)
            vtn_root = VolumeTreeNode(ind=len(self.vtn_list), zyx_vox=(
                origins_center[0], origins_center[1], origins_center[2]), radius=1)

            self.vtn_list = [vtn_root]
            self.refined_path_img = np.zeros_like(path_img, dtype=np.float32)

            for oy, ox, oz in origin_coords:
                oy = int(oy)
                ox = int(ox)
                oz = int(oz)
                if children_dict.get((oy * W + ox) * D + oz):
                    self.refined_path_img[oy, ox, oz] = radii_map[oy, ox, oz]
                    self.branches_origins_img[oy, ox, oz] = 1
                    self._dfs(vtn_root, (oy, ox, oz), children_dict,
                              radii_map, endpoints, W, D)

            self.branches_path_img[self.refined_path_img > 0] = component_ind

            if len(self.vtn_list) > 5:
                volume_tree = VolumeTree(
                    nodes=self.vtn_list, shape=shape, voxel_size=voxel_size)
                volume_trees.append(volume_tree)

            # save refined path image for debug
            # save_nifti_np(self.refined_path_img, affine, None, "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/refined_path_img.nii.gz")

        # save_nifti_np(self.branches_path_img, affine, None,
        #               'C:/git/gfxEngine/medGfxEngine/volumes/shared/280/branches_path_img.nii.gz')
        # save_nifti_np(self.branches_origins_img, affine, None,
        #               'C:/git/gfxEngine/medGfxEngine/volumes/shared/280/branches_origins_img.nii.gz')

        return volume_trees

    def _smooth_single_tree(self, volume_tree: VolumeTree, tube_seg: np.ndarray, scan: np.ndarray, affine: np.ndarray) -> VolumeTree:
        smooth_factor = 3
        for branch in volume_tree.branches:
            self._smooth_branch_with_splines(
                branch.nodes, smooth_factor=smooth_factor
            )

        for node in volume_tree.nodes:
            if node.parent is None:
                continue
            node.zyx_vox, node.radius = self._refine_pos_and_radius(
                node.zyx_vox, node.radius, node.parent.zyx_vox, tube_seg, scan, affine)


        for branch in volume_tree.branches:
            nodes = branch.nodes
            if len(nodes) >= 4:
                for i in range(len(nodes)-3, len(nodes)-1):
                    nodes[i+1].radius = nodes[i].radius
                    # nodes[-1].radius = nodes[-2].radius = nodes[-3].radius #junction radius calculation isnt accurate in junctios

            self._smooth_branch_with_splines(
                branch.nodes, smooth_factor=smooth_factor
            )

        return volume_tree

    def _smooth_branch_with_splines(
        self,
        nodes: list[VolumeTreeNode],
        smooth_factor: float = 3.0,
    ) -> None:
        """
        Smooth node coordinates and radii for a single branch using spline fits.
        """
        if len(nodes) < 3:
            return

        coords = np.array([node.zyx_vox for node in nodes])
        radii = np.array([node.radius for node in nodes])

        z, y, x = coords.T
        spline_order = min(3, len(nodes) - 1)
        try:
            tck, u = splprep([z, y, x], s=smooth_factor, k=spline_order)  # *len(nodes))
            z_s, y_s, x_s = splev(u, tck)
            coords = np.vstack([z_s, y_s, x_s]).T

            tck_r = splrep(u, radii, s=smooth_factor, k=spline_order)  # *len(nodes))
            radii = splev(u, tck_r)
        except (TypeError, ValueError, np.linalg.LinAlgError):
            return

        for i, node in enumerate(nodes):
            node.zyx_vox = (coords[i, 0], coords[i, 1], coords[i, 2])
            node.radius = radii[i]

    def _prune_single_tree(self, volume_tree: VolumeTree, skip_rate=4) -> VolumeTree:
        '''
        the function goes over all branches in the tree and kwwps only node_list[:::skip_rate]
        '''
        branches = [b.nodes.copy() for b in volume_tree.branches]
        new_nodes = {volume_tree.root.zyx_vox: VolumeTreeNode(
            ind=0, zyx_vox=volume_tree.root.zyx_vox, radius=volume_tree.root.radius)}
        new_nodes[volume_tree.root.zyx_vox].parent = None
        new_nodes[volume_tree.root.zyx_vox].parent = None
        for i, branch in enumerate(branches):
            if len(branch) == 2:
                pass
            elif len(branch) < skip_rate + 2:
                branches[i] = [branch[0]] + \
                    [branch[len(branch) // 2]] + [branch[-1]]
            else:
                branches[i] = [branch[0]] + \
                    branch[skip_rate // 2:-1:skip_rate] + [branch[-1]]
            # discard branches with 3 or less nodes which have leaf nodes
            if len(branches[i]) <= 3 and len(branches[i][-1].child) == 0:
                continue

            for parent, child in zip(branches[i][:-1], branches[i][1:]):
                if parent.zyx_vox not in new_nodes:
                    new_nodes[parent.zyx_vox] = VolumeTreeNode(
                        ind=len(new_nodes), zyx_vox=parent.zyx_vox, radius=parent.radius)
                if child.zyx_vox not in new_nodes:
                    new_nodes[child.zyx_vox] = VolumeTreeNode(
                        ind=len(new_nodes), zyx_vox=child.zyx_vox, radius=child.radius)
                new_nodes[child.zyx_vox].parent = new_nodes[parent.zyx_vox]
        volume_tree = VolumeTree(
            nodes=list(new_nodes.values()),
            shape=volume_tree.shape,
            voxel_size=volume_tree.voxel_size
        )

        # delete branches with 3 or less nodes which have leaf nodes
        # leaves = volume_tree.get_leaves()
        # branches_to_remove = []
        # for leaf in leaves:
        #     curr_branch_id = leaf.parent.branch_id
        #     grandparent_branch = leaf.parent.parent.parent.branch_id
        #     if curr_branch_id != grandparent_branch:
        #         branches_to_remove.append(curr_branch_id)
        # # TODO - is this safe
        # branches_to_remove.sort(reverse=True)
        # for branch in branches_to_remove:
        #     del volume_tree.branches[branch]

        return volume_tree

    def _smooth_trees_branches(self, seg_volume_trees: list[VolumeTree], tube_seg: np.ndarray, scan: np.ndarray, affine: np.ndarray) -> list[VolumeTree]:
        if self._gpu_enabled:
            scan_work = scan if isinstance(scan, cp.ndarray) else cp.asarray(scan)
            tube_seg_work = tube_seg if isinstance(tube_seg, cp.ndarray) else cp.asarray(tube_seg)
        else:
            scan_work = scan
            tube_seg_work = tube_seg
        for i in range(len(seg_volume_trees)):
            seg_volume_trees[i] = self._smooth_single_tree(
                seg_volume_trees[i], tube_seg_work, scan_work, affine)
        return seg_volume_trees

    def _prune_trees_nodes(self, seg_volume_trees: list[VolumeTree]) -> list[VolumeTree]:
        for i in range(len(seg_volume_trees)):
            seg_volume_trees[i] = self._prune_single_tree(seg_volume_trees[i])
        return seg_volume_trees

    def _build_subtree_with_new_root(
        self,
        volume_tree: VolumeTree,
        subtree_root: VolumeTreeNode,
        new_root_coord: tuple[int, int, int],
        new_root_radius: float,
        use_new_root: bool
    ) -> VolumeTree:
        stack = [subtree_root]
        subtree_nodes = []
        while stack:
            node = stack.pop()
            subtree_nodes.append(node)
            stack.extend(node.child)

        old_to_new = {
            old: VolumeTreeNode(-1, tuple(old.zyx_vox), float(old.radius))
            for old in subtree_nodes
        }
        for old in subtree_nodes:
            new_node = old_to_new[old]
            if old.parent in old_to_new:
                new_node.parent = old_to_new[old.parent]

        new_subtree_root = old_to_new[subtree_root]
        if use_new_root:
            new_root_node = VolumeTreeNode(
                -1, tuple(new_root_coord), float(new_root_radius))
            new_subtree_root.parent = new_root_node
            nodes = [new_root_node] + list(old_to_new.values())
        else:
            new_subtree_root.parent = None
            nodes = list(old_to_new.values())

        return VolumeTree(nodes, volume_tree.shape, volume_tree.voxel_size, branch_id_shift=volume_tree.branch_id_shift)

    def split_hub_roots(
        self,
        volume_trees: list[VolumeTree],
        tube_seg: np.ndarray,
        hub_degree_threshold: int = 7,
        use_edt_root: bool = True
    ) -> list[VolumeTree]:
        if not volume_trees or hub_degree_threshold <= 0:
            return volume_trees
        if not use_edt_root:
            split_trees = []
            for tree in volume_trees:
                root = tree.root
                if root.num_children <= hub_degree_threshold:
                    split_trees.append(tree)
                    continue
                for child in root.child:
                    child_coord = tuple(int(round(c)) for c in child.zyx_vox)
                    split_trees.append(
                        self._build_subtree_with_new_root(
                            tree,
                            child,
                            child_coord,
                            float(child.radius),
                            use_new_root=False,
                        )
                    )
            return split_trees

        seg_mask = tube_seg > 0
        voxel_size = np.asarray(volume_trees[0].voxel_size, dtype=float)
        edt = fast_distance_transform_edt(seg_mask, sampling=voxel_size)
        sy, sx, sz = seg_mask.shape

        def round_coord(coord):
            return (
                int(round(coord[0])),
                int(round(coord[1])),
                int(round(coord[2])),
            )

        def in_bounds(coord):
            y, x, z = coord
            return 0 <= y < sy and 0 <= x < sx and 0 <= z < sz

        def edge_line(start, end):
            line = bresenham_line_3d(list(start), list(end))
            bounded_line = []
            for p in line:
                y, x, z = int(p[0]), int(p[1]), int(p[2])
                if 0 <= y < sy and 0 <= x < sx and 0 <= z < sz:
                    bounded_line.append((y, x, z))
            return bounded_line

        split_trees = []
        for tree in volume_trees:
            root = tree.root
            if root.num_children <= hub_degree_threshold:
                split_trees.append(tree)
                continue

            root_coord = round_coord(root.zyx_vox)
            child_entries = []
            for child in root.child:
                child_coord = round_coord(child.zyx_vox)
                line = edge_line(root_coord, child_coord)
                if not line and in_bounds(child_coord):
                    line = [child_coord]

                if line:
                    line_arr = np.asarray(line, dtype=np.intp)
                    line_in_seg = seg_mask[
                        line_arr[:, 0], line_arr[:, 1], line_arr[:, 2]
                    ]
                    candidate_arr = line_arr[1:50]
                    if candidate_arr.size > 0:
                        candidate_arr = candidate_arr[
                            seg_mask[
                                candidate_arr[:, 0],
                                candidate_arr[:, 1],
                                candidate_arr[:, 2],
                            ]
                        ]
                    else:
                        candidate_arr = np.empty((0, 3), dtype=np.intp)
                    line_in_seg_arr = line_arr[line_in_seg]
                    if line_in_seg_arr.size > 0:
                        line_in_seg_mm = (
                            line_in_seg_arr.astype(np.float64, copy=False)
                            * voxel_size
                        )
                    else:
                        line_in_seg_mm = np.empty((0, 3), dtype=np.float64)
                else:
                    candidate_arr = np.empty((0, 3), dtype=np.intp)
                    line_in_seg_mm = np.empty((0, 3), dtype=np.float64)

                child_entries.append(
                    (child, child_coord, candidate_arr, line_in_seg_mm)
                )

            for i, (child, child_coord, candidate_arr, _) in enumerate(child_entries):
                cand_coord = None
                cand_radius = None
                for coord in candidate_arr:
                    cy, cx, cz = int(coord[0]), int(coord[1]), int(coord[2])
                    radius = float(edt[cy, cx, cz])
                    if radius <= 0:
                        continue
                    cand_mm = coord.astype(np.float64, copy=False) * voxel_size
                    radius_sq = radius * radius
                    overlaps_other = False
                    for j, (_, _, _, other_line_mm) in enumerate(child_entries):
                        if i == j or other_line_mm.shape[0] == 0:
                            continue
                        diff = other_line_mm - cand_mm
                        if np.any(np.einsum("ij,ij->i", diff, diff) <= radius_sq):
                            overlaps_other = True
                            break
                    if overlaps_other:
                        continue
                    cand_coord = (cy, cx, cz)
                    cand_radius = radius
                    break

                if cand_coord is None:
                    cand_coord = child_coord
                    if in_bounds(cand_coord) and seg_mask[cand_coord]:
                        cand_radius = float(edt[cand_coord])
                    else:
                        cand_radius = float(child.radius)

                use_new_root = cand_coord != child_coord
                split_trees.append(
                    self._build_subtree_with_new_root(
                        tree, child, cand_coord, cand_radius, use_new_root
                    )
                )

        return split_trees

    def _push_up_junctions(self, seg_volume_trees: list[VolumeTree]) -> list[VolumeTree]:
        new_volume_trees = []
        for volume_tree in seg_volume_trees:
            nodes = []

            def collect_nodes(vtn: VolumeTreeNode):
                for child in vtn.child:
                    collect_nodes(child)
                nodes.append(vtn)
            collect_nodes(volume_tree.root)
            node_to_depth = {node: idx for idx, node in enumerate(nodes)}

            new_nodes_map = {node: VolumeTreeNode(
                ind=node.id, zyx_vox=node.zyx_vox, radius=node.radius) for node in nodes}
            for node in nodes:
                if node.parent is not None:
                    new_nodes_map[node].parent = new_nodes_map[node.parent]
            new_nodes_map[volume_tree.root].parent = None
            new_nodes_map[volume_tree.root].parent = None
            deleted_nodes = set()

            # sort tree branches by depth usding nodes list index
            branches = volume_tree.branches
            branches.sort(
                key=lambda b: node_to_depth[b.nodes[0]], reverse=True)
            for branch in branches:
                if (len(branch.nodes) < 4):
                    continue
                if branch.nodes[0].parent is None:
                    continue
                if (len(branch.nodes[-1].child) <= 1):
                    continue
                deleted_nodes.add(branch.nodes[-1])
                for child in branch.nodes[-1].child:
                    new_nodes_map[child].parent = new_nodes_map[branch.nodes[-2]]
                deleted_nodes.add(branch.nodes[1])
                new_nodes_map[branch.nodes[2]
                              ].parent = new_nodes_map[branch.nodes[1]].parent
            new_nodes = [
                new_node for node, new_node in new_nodes_map.items() if node not in deleted_nodes
            ]
            for i, node in enumerate(new_nodes):
                node.id = i
            new_volume_tree = VolumeTree(
                nodes=new_nodes,
                shape=volume_tree.shape,
                voxel_size=volume_tree.voxel_size
            )
            if len(new_volume_tree.nodes) > 3:
                new_volume_trees.append(new_volume_tree)
        return new_volume_trees

    def create_tree(self, scan, tube_seg, travel_time, endpoints, target_map, dist_from_boundary_mm, affine, hub_degree_threshold: int = 5, use_edt_root: bool = True) -> tuple[list[VolumeTree], np.ndarray, np.ndarray]:
        total_start = perf_counter()

        step_start = perf_counter()
        path_img, parent_img = self._trace_paths(
            travel_time, endpoints, target_map)
        logger.info(
            "VolumeTreeCreator.create_tree step=%s elapsed=%.3fs",
            "trace_paths",
            perf_counter() - step_start,
        )

        step_start = perf_counter()
        seg_volume_trees = self._to_volume_tree(
            path_img, parent_img, target_map, endpoints, dist_from_boundary_mm, affine)
        logger.info(
            "VolumeTreeCreator.create_tree step=%s elapsed=%.3fs",
            "to_volume_tree",
            perf_counter() - step_start,
        )

        step_start = perf_counter()
        seg_volume_trees = self.split_hub_roots(
            seg_volume_trees,
            tube_seg,
            hub_degree_threshold=hub_degree_threshold,
            use_edt_root=use_edt_root)
        logger.info(
            "VolumeTreeCreator.create_tree step=%s elapsed=%.3fs",
            "split_hub_roots",
            perf_counter() - step_start,
        )

        step_start = perf_counter()
        seg_volume_trees = self._push_up_junctions(seg_volume_trees)
        logger.info(
            "VolumeTreeCreator.create_tree step=%s elapsed=%.3fs",
            "push_up_junctions",
            perf_counter() - step_start,
        )

        step_start = perf_counter()
        seg_volume_trees = self._prune_trees_nodes(seg_volume_trees)
        logger.info(
            "VolumeTreeCreator.create_tree step=%s elapsed=%.3fs",
            "prune_trees_nodes",
            perf_counter() - step_start,
        )

        tube_seg = tube_seg.astype('float')
        step_start = perf_counter()
        seg_volume_trees = self._smooth_trees_branches(
            seg_volume_trees, tube_seg, scan, affine)
        logger.info(
            "VolumeTreeCreator.create_tree step=%s elapsed=%.3fs",
            "smooth_trees_branches",
            perf_counter() - step_start,
        )

        logger.info(
            "VolumeTreeCreator.create_tree total_elapsed=%.3fs trees=%d",
            perf_counter() - total_start,
            len(seg_volume_trees),
        )
        return seg_volume_trees, path_img, parent_img
