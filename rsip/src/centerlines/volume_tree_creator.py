from rsip.src.centerlines.utils import reslice_plane, farthest_point_from_boundary, affine_to_voxel_sizes, fast_binary_closing_gpu, fast_gray_dilation, circularity_score, get_central_component, circle_fit_on_slice
from rsip.src.centerlines.enums_and_configs import SliceCenteringMethod, SliceCenteringIntensity
from rsip.src.utils.io import load_nifti_np, save_nifti_np

from evo.skeleton_graph.volume_tree_node import VolumeTreeNode
from evo.skeleton_graph.volume_tree import VolumeTree

import scipy.ndimage as ndi
import cv2
import numpy as np
from scipy.interpolate import splprep, splev
from scipy.interpolate import splrep


class VolumeTreeCreator:
    def __init__(self, slice_centering_method: SliceCenteringMethod, split_tree_to_ccs: bool, slice_centering_intensity: SliceCenteringIntensity):
        self.slice_centering_method = slice_centering_method
        self.split_tree_to_ccs = split_tree_to_ccs
        self.slice_centering_intensity = slice_centering_intensity
        self.vtn_list = []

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

        endpoint_indices = np.argwhere(endpoints)
        # we do two passes on the routes because we want to skeletonize the paths to avoid thick paths

        path_img_from_prev_endpoints = np.zeros_like(path_img, dtype=np.uint8)
        parent_img = np.zeros(travel_time_filled.shape + (3,), dtype=np.int16)
        for yxz in endpoint_indices:
            current = np.array(yxz, dtype=np.int32)
            prev = None
            while True:
                if prev is not None:
                    parent_img[tuple(prev)] = current
                if path_img[tuple(current)] == 1:
                    break
                val = travel_time_filled[tuple(current)]
                if np.isinf(val) or np.isnan(val):
                    break
                path_img[tuple(current)] = 1
                if target_map[tuple(current)] or np.any(current == 0):
                    break

                neighborhood = travel_time_filled[
                    current[0] - 1: current[0] + 2,
                    current[1] - 1: current[1] + 2,
                    current[2] - 1: current[2] + 2,
                ]

                # prefer path_img at neighborhood which doesnt belong to this endpoint
                path_img_from_prev_endpoints_neighborhood = path_img_from_prev_endpoints[
                    current[0] - 1: current[0] + 2,
                    current[1] - 1: current[1] + 2,
                    current[2] - 1: current[2] + 2,
                ]
                neighborhood[path_img_from_prev_endpoints_neighborhood == 1] = np.min(
                    neighborhood)/2

                if np.min(neighborhood) == neighborhood[1, 1, 1]:
                    break
                step = np.unravel_index(
                    np.argmin(neighborhood), neighborhood.shape)
                step = np.array(step) - 1
                if np.all(step == 0):
                    break
                prev = current.copy()
                current += step
            path_img_from_prev_endpoints[path_img > 0] = 1

        return path_img, parent_img

    def _refine_pos_and_radius(self, coord: tuple[int, int, int], r: float, parent_coords: tuple[int, int, int], tube_seg: np.ndarray, scan: np.ndarray, affine: np.ndarray) -> tuple[tuple[int, int, int], float] | None:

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
        resliced_scan = reslice_plane(scan, np.array(coord), ortho1, ortho2, slice_size=(
            r*resolution_factor*scale_factor, r*resolution_factor*scale_factor), spacing=1.0/scale_factor)
        reslices_seg = reslice_plane(tube_seg, np.array(coord), ortho1, ortho2,
                                     slice_size=(r * resolution_factor * scale_factor,
                                                 r * resolution_factor * scale_factor),
                                     spacing=1.0 / scale_factor)

        reslices_seg = (reslices_seg > 0.5).astype('int')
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
            reslices_seg_mm = cv2.resize(
                reslices_seg, None, fx=ortho1_len, fy=ortho2_len, interpolation=cv2.INTER_NEAREST)
            resliced_scan_mm = cv2.resize(resliced_scan, None, fx=ortho1_len, fy=ortho2_len,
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

            # if new_x is not None and new_r is not None and r<1.5 and r>0.8:
            #
            #     new_x_scaled = int(new_x * (ortho1_len))
            #     new_y_scaled = int(new_y * (ortho2_len))
            #     reslices_seg_mm_rgb = cv2.cvtColor((reslices_seg_mm*108+thr_img*147).astype(np.float32), cv2.COLOR_GRAY2BGR)
            #     #reslices_seg_mm_rgb = cv2.cvtColor((thr_img*255).astype(np.float32), cv2.COLOR_GRAY2BGR)
            #
            #     reslices_seg_mm_rgb = cv2.circle(reslices_seg_mm_rgb, (new_x_scaled, new_y_scaled), int(new_r * scale_factor), (1, 0, 0), 1)
            #     reslices_seg_mm_rgb = cv2.circle(reslices_seg_mm_rgb, (reslices_seg_mm_rgb.shape[1] // 2, reslices_seg_mm_rgb.shape[0] // 2),int(r * scale_factor), (0, 0, 1), 1)
            #
            #     resliced_scan_mm_rgb = cv2.cvtColor(resliced_scan_mm.astype(np.float32)/np.max(resliced_scan_mm), cv2.COLOR_GRAY2BGR)
            #     resliced_scan_mm_rgb = cv2.circle(resliced_scan_mm_rgb.astype(np.float32), (new_x_scaled, new_y_scaled), int(new_r * scale_factor), (1, 0, 0), 1)
            #     resliced_scan_mm_rgb = cv2.circle(resliced_scan_mm_rgb.astype(np.float32), (resliced_scan_mm_rgb.shape[1] // 2, resliced_scan_mm_rgb.shape[0] // 2), int(r * scale_factor), (0, 0, 1), 1)
            #
            #     cv2.imshow('dist_mm', (reslices_seg_mm_rgb / reslices_seg_mm_rgb.max()).astype(np.float32))
            #     cv2.imshow('scan_mm', (resliced_scan_mm_rgb - resliced_scan_mm_rgb.min()) / (resliced_scan_mm_rgb.max() - resliced_scan_mm_rgb.min()))
            #     cv2.waitKey(0)
            #     cv2.destroyAllWindows()
            # print(circularity_score_value)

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

    def _dfs(self, parent_vtn, coord, added_to_paths_map, children_dict, radii_map, endpoints, affine):
        '''
        Depth-First Search to find all paths from origins to endpoints.
        Each stored node contains a coordinate and a radii in this coordinate.
        The paths are ordered from the origin towards the endpoints.
        '''
        y, x, z = coord

        # if reached an endpoint - save the path
        if endpoints[y, x, z]:
            return

        if parent_vtn not in self.vtn_list:
            raise ValueError(
                f'Parent node id {getattr(parent_vtn, "id", None)} for coord {(y, x, z)} is not in vtn_list')

        r = radii_map[y, x, z]
        if r < 0:
            print('negative radius!')
        vtn = VolumeTreeNode(ind=len(self.vtn_list), zyx_vox=(
            y, x, z), radius=r, parent=parent_vtn)
        self.vtn_list.append(vtn)

        if len(children_dict.get((y, x, z), [])) < 2:
            vtn.zyx_vox, vtn.radius = coord, r
            # vtn.zyx_vox = tuple(
            #    c+0.5 for c, d in zip(vtn.zyx_vox, affine_to_voxel_sizes(affine)))
            zyx = np.array(vtn.zyx_vox).astype('int')
            self.refined_path_img[zyx[0], zyx[1], zyx[2]] = vtn.radius

        # recurse into children
        for child in children_dict.get((y, x, z), []):
            self._dfs(vtn, child, added_to_paths_map,
                      children_dict, radii_map, endpoints, affine)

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
            py, px, pz = parent_img[y, x, z].astype(int)
            if py == y and px == x and pz == z:
                continue  # no parent
            if endpoints[py, px, pz]:
                continue  # parent is endpoint - stop
            if px == 0 and py == 0 and pz == 0:
                continue  # invalid parent
            if path_img[py, px, pz] == 0 and origins[py, px, pz] == 0 and endpoints[py, px, pz] == 0:
                raise ValueError(
                    f'Parent {py, px, pz} of {y, x, z} is not in routes_map, origins or endpoints')

            if 0 <= py and py < H and 0 <= px and px < W and 0 <= pz and pz < D:
                children_dict.setdefault((py, px, pz), []).append((y, x, z))

        # save junctions for debug
        junctions_img = np.zeros_like(path_img, dtype=np.uint8)
        for parent, children in children_dict.items():
            if len(children) >= 2:
                junctions_img[parent] = 1
        # save_nifti_np(junctions_img, affine, None, "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/junctions.nii.gz")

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

        for component_ind in range(1, num+1):
            origin = labeled_origin == component_ind
            origin_coords = np.argwhere(origin)

            # ---- Launch DFS from each origin ----
            added_to_paths_map = np.zeros_like(path_img, dtype=bool)
            origins_center = np.mean(origin_coords, axis=0)
            vtn_root = VolumeTreeNode(ind=len(self.vtn_list), zyx_vox=(
                origins_center[0], origins_center[1], origins_center[2]), radius=1)

            self.vtn_list = [vtn_root]
            self.refined_path_img = np.zeros_like(path_img, dtype=np.float32)

            for oy, ox, oz in origin_coords:
                if len(children_dict.get((oy, ox, oz), [])) > 0:
                    self.refined_path_img[oy, ox, oz] = radii_map[oy, ox, oz]
                    self.branches_origins_img[oy, ox, oz] = 1
                    self._dfs(vtn_root, (oy, ox, oz), added_to_paths_map,
                              children_dict, radii_map, endpoints, affine)

            self.branches_path_img[self.refined_path_img > 0] = component_ind

            if len(self.vtn_list) > 5:
                voxel_size = affine_to_voxel_sizes(affine)
                shape = np.array(path_img.shape)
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
        for branch in volume_tree.branches:
            nodes = branch.nodes

            if len(nodes) < 2:
                continue

            coords = np.array([node.zyx_vox for node in nodes])
            radii = np.array([node.radius for node in nodes])
            for i, (coord, r) in enumerate(zip(coords[1:], radii[1:])):
                parent_coords = coords[i]
                nodes[i+1].zyx_vox, nodes[i+1].radius = self._refine_pos_and_radius(
                    coord, r, parent_coords, tube_seg, scan, affine)

            if len(nodes) < 4:
                continue

            for i in range(len(nodes)-3, len(nodes)-1):
                nodes[i+1].radius = nodes[i].radius
                # nodes[-1].radius = nodes[-2].radius = nodes[-3].radius #junction radius calculation isnt accurate in junctios

        for branch in volume_tree.branches:
            nodes = branch.nodes
            if len(nodes) < 4:
                continue
            coords = np.array([node.zyx_vox for node in nodes])
            radii = np.array([node.radius for node in nodes])
            # Smooth coordinates

            smooth_factor = 3
            z, y, x = coords.T
            tck, u = splprep([z, y, x], s=smooth_factor)  # *len(nodes))
            x_s, y_s, z_s = splev(u, tck)
            coords = np.vstack([x_s, y_s, z_s]).T

            tck_r = splrep(u, radii, s=smooth_factor)  # *len(nodes))
            radii = splev(u, tck_r)

            for i, node in enumerate(branch.nodes):
                node.zyx_vox = (coords[i, 0], coords[i, 1], coords[i, 2])
                node.radius = radii[i]

        return volume_tree

    def _prune_single_tree(self, volume_tree: VolumeTree, skip_rate=4) -> VolumeTree:
        '''
        the function goes over all branches in the tree and kwwps only node_list[:::skip_rate]
        '''
        branches = [b.nodes.copy() for b in volume_tree.branches]
        new_nodes = {volume_tree.root.zyx_vox: VolumeTreeNode(
            ind=0, zyx_vox=volume_tree.root.zyx_vox, radius=volume_tree.root.radius)}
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
        for i in range(len(seg_volume_trees)):
            seg_volume_trees[i] = self._smooth_single_tree(
                seg_volume_trees[i], tube_seg, scan, affine)
        return seg_volume_trees

    def _prune_trees_nodes(self, seg_volume_trees: list[VolumeTree]) -> list[VolumeTree]:
        for i in range(len(seg_volume_trees)):
            seg_volume_trees[i] = self._prune_single_tree(seg_volume_trees[i])
        return seg_volume_trees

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

    def create_tree(self, scan, tube_seg, travel_time, endpoints, target_map, dist_from_boundary_mm, affine):
        path_img, parent_img = self._trace_paths(
            travel_time, endpoints, target_map)
        seg_volume_trees = self._to_volume_tree(
            path_img, parent_img, target_map, endpoints, dist_from_boundary_mm, affine)
        seg_volume_trees = self._push_up_junctions(seg_volume_trees)
        seg_volume_trees = self._prune_trees_nodes(seg_volume_trees)
        tube_seg = tube_seg.astype('float')
        seg_volume_trees = self._smooth_trees_branches(
            seg_volume_trees, tube_seg, scan, affine)
        return seg_volume_trees, path_img, parent_img
