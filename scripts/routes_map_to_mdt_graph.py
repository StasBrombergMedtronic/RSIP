from src.utils.vtk_visualizer import Visualizer
import numpy as np
from pathlib import Path
import nibabel as nib
import time
from scipy.ndimage import binary_dilation
from src.utils.io import load_nifti_np, save_nifti_np
import open3d as o3d
from scipy import interpolate
from sklearn.neighbors import NearestNeighbors
from src.utils.colors import int_to_color

import nibabel as nib
import numpy as np
from nibabel.orientations import axcodes2ornt, io_orientation, inv_ornt_aff, apply_orientation

from evo.skeleton_graph.volume_tree_node import VolumeTreeNode
from evo.skeleton_graph.volume_tree import VolumeTree
from evo.common.ct_volume_data import CTVolumeDataLoader
from src.utils.io import write_ctvolume, read_ctvolume


class routes_map_to_routes_list:
    def __init__(self, routes_map, parent_map, radii_map, origins, endpoints, tube_seg, affine):
        self.routes_map = routes_map
        self.parent_map = parent_map
        self.radii_map = radii_map
        self.origins = origins
        self.endpoints = endpoints
        self.tube_seg = tube_seg
        self.affine = affine

        self.vtn_ind=0
        self.vtn_list = []
        self.paths = None

    def _dfs(self, parent_vtn, coord, path, added_to_paths_map, children_dict, radii_map, endpoints, paths):
        '''
        Depth-First Search to find all paths from origins to endpoints.
        Unlike the regular DFS, the function saves all paths from endpoints to the last already-visited point such that only
        junctions can be stored more than once in different paths.
        Each stored node contains a coordinate and a radii in this coordinate.
        The paths are ordered towards the endpoints.
        '''
        y, x, z = coord



        path.append((y, x, z, radii_map[y, x, z]))

        r = self.radii_map[y, x, z]

        # coord_vox = np.array([x, y, z, 1.0])
        # coord_world = self.affine @ coord_vox
        # x_w, y_w, z_w = coord_world[:3]
        # vtn = VolumeTreeNode(ind=len(self.vtn_list), zyx_vox=(z_w, y_w, x_w), radius=r, parent=parent_vtn)
        vtn = VolumeTreeNode(ind=len(self.vtn_list), zyx_vox=(y, x, z), radius=r, parent=parent_vtn)

        self.vtn_list.append(vtn)

        if len(children_dict.get((y, x, z), []))<2:
            #randomly skip nodes with single child to reduce path count
            do_skip = np.random.rand() < 0.75
            #do_skip=True
            if do_skip:
                #continue to child without adding current node to path
                self.vtn_list.pop()
                if len(children_dict.get((y, x, z), []))==1:
                    child = children_dict.get((y, x, z), [])[0]
                    self._dfs(parent_vtn, child, path, added_to_paths_map, children_dict, radii_map, endpoints, paths)
                path.pop()
                return

        # if reached an endpoint - save the path
        if endpoints[y, x, z]:
            # Build path from last visited to current endpoint
            path_to_save  = []  # [(y, x, z, radii_map[y, x, z]),]
            for py, px, pz, r in reversed(path):
                path_to_save .append((py, px, pz, r))
                if added_to_paths_map[py, px, pz]:
                    break
                added_to_paths_map[py, px, pz] = True
            paths.append(list(reversed(path_to_save)))  # origin -> endpoint
            path.pop()
            return



        # recurse into children
        for child in children_dict.get((y, x, z), []):
            #build volume_tree_node

            self._dfs(vtn, child, path, added_to_paths_map, children_dict, radii_map, endpoints, paths)

        path.pop()

    def subsample_routes(self, step=3):
        """
        Subsample the routes map by keeping every 'step'-th voxel along each path.

        Args:
            step (int): The step size for subsampling. Default is 5.
        """
        if self.paths is None:
            raise ValueError("Paths have not been computed yet. Please run the 'run' method first.")

        subsampled_paths = []

        for path in self.paths:
            subsampled_path = [path[0],]
            for i in range(step, len(path), step):
                y, x, z, r = path[i]
                subsampled_path.append((y, x, z, r))
            #if last point is not included, add it
            if subsampled_path[-1] != path[-1]:
                subsampled_path.append(path[-1])
            subsampled_paths.append(subsampled_path)

        return subsampled_paths

    # --------------------------
    # Visualize route with tubes
    # --------------------------
    def create_frustum_between_points(self, p1, p2, radius1, radius2):
        """
        Create an Open3D frustum (truncated cone) mesh between two 3D points.
        radius1 is at p1, radius2 is at p2.
        """
        p1 = np.array(p1, dtype=float)
        p2 = np.array(p2, dtype=float)
        axis = p2 - p1
        height = np.linalg.norm(axis)
        if height < 1e-6:
            return None

        # create default cylinder
        mesh = o3d.geometry.TriangleMesh.create_cylinder(radius=radius1, height=height, split=1)
        mesh.compute_vertex_normals()

        # scale upper radius to get a frustum
        vertices = np.asarray(mesh.vertices)
        vertices[:len(vertices)//2, 0] *= radius2/radius1
        vertices[:len(vertices)//2, 1] *= radius2/radius1
        mesh.vertices = o3d.utility.Vector3dVector(vertices)

        # align cylinder z-axis to axis vector
        z_axis = np.array([0, 0, 1.0])
        axis_norm = axis / height
        v = np.cross(z_axis, axis_norm)
        if np.linalg.norm(v) < 1e-6:
            R = np.eye(3)
        else:
            c = np.dot(z_axis, axis_norm)
            vx = np.array([[0, -v[2], v[1]],
                           [v[2], 0, -v[0]],
                           [-v[1], v[0], 0]])
            R = np.eye(3) + vx + vx @ vx * (1 / (1 + c))

        mesh.rotate(R, center=np.zeros(3))
        mesh.translate(p1 + axis / 2.0)
        mesh.paint_uniform_color([0.8, 0.2, 0.2])  # red
        return mesh

    def create_cylinder_between_points(self, p1, p2, radius):
        """
        Create an Open3D cylinder mesh between two 3D points.
        """
        p1 = np.array(p1, dtype=float)
        p2 = np.array(p2, dtype=float)
        axis = p2 - p1
        height = np.linalg.norm(axis)
        if height < 1e-6:
            return None

        # create default cylinder
        cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=height)
        cylinder.compute_vertex_normals()

        # align cylinder z-axis to axis vector
        z_axis = np.array([0, 0, 1.0])
        axis_norm = axis / height
        v = np.cross(z_axis, axis_norm)
        if np.linalg.norm(v) < 1e-6:
            R = np.eye(3)
        else:
            c = np.dot(z_axis, axis_norm)
            vx = np.array([[0, -v[2], v[1]],
                           [v[2], 0, -v[0]],
                           [-v[1], v[0], 0]])
            R = np.eye(3) + vx + vx @ vx * (1 / (1 + c))

        cylinder.rotate(R, center=np.zeros(3))
        cylinder.translate(p1 + axis / 2.0)
        cylinder.paint_uniform_color([0.8, 0.2, 0.2])  # red
        return cylinder

    def visualize_route(self):
        """
        Visualize 3D route as tubes connecting each voxel to its parent
        """

        geometries = []

        for p in self.paths:
            for i in range(1, len(p)):
                p_prev = p[i - 1]
                p_cur = p[i]
                cyl = self.create_frustum_between_points(p_prev[:-1], p_cur[:-1], p_prev[-1], p_cur[-1])
                if cyl is not None:
                    geometries.append(cyl)

        o3d.visualization.draw_geometries(geometries)

    def smooth_pts_with_spline(self, pts: np.ndarray, smooth_factor: float, num_points: int = 100,
                               pts_weights: np.ndarray | None = None) -> np.ndarray:
        """
        Smooth a set of 3D points using spline interpolation.

        Args:
            pts (np.ndarray): Input points as a NumPy array of shape (N, 3).
            smooth_factor (float): Smoothing factor for the spline.
            num_points (int, optional): Number of points in the smoothed curve. Defaults to 100.
            pts_weights (np.ndarray, optional): Weights for each point in the input array.

        Returns:
            np.ndarray: Smoothed points as a NumPy array of shape (num_points, 3).
        """
        # remove identical rows and keep order
        _, unique_indices = np.unique(np.round(pts, 3), axis=0, return_index=True)
        sorted_indices = np.sort(unique_indices)

        pts = pts[np.sort(sorted_indices)]
        if pts_weights is not None:
            pts_weights = pts_weights[np.sort(sorted_indices)]

        # If there are too few points, return the original points
        if len(pts) < 5:
            return pts

        try:
            tck, u = interpolate.splprep([pts[:, 0], pts[:, 1], pts[:, 2]], s=len(pts) * smooth_factor, per=False,
                                         w=np.exp(pts_weights.data))
        except:
            # Retry with a higher smoothing factor in case of failure
            tck, u = interpolate.splprep([pts[:, 0], pts[:, 1], pts[:, 2]], s=len(pts) * smooth_factor * 1.5, per=False,
                                         w=np.exp(pts_weights.data))

        u_new = np.linspace(u.min(), u.max(), num_points)
        x_new, y_new, z_new = interpolate.splev(u_new, tck, der=0)
        return np.stack([x_new, y_new, z_new], axis=1)

    def refine_paths_with_spline(self, junction_map, smooth_factor=1.0, num_points=100):
        """
        Refine each path using spline interpolation.

        Args:
            smooth_factor (float): Smoothing factor for the spline.
            num_points (int): Number of points in the smoothed curve.

        Returns:
            list of refined paths, where each path is a list of tuples (y,x,z,radius)
        """
        if self.paths is None:
            raise ValueError("Paths have not been computed yet. Please run the 'run' method first.")

        refined_paths = []
        visulizer = Visualizer()
        for ind, path in enumerate(self.paths):
            pts = np.array([p[:-1] for p in path])  # Extract (y, x, z) coordinates
            radii = np.array([p[-1] for p in path])  # Extract radii

            if len(pts) < 5:
                refined_paths.append(path)
                #visulizer.add_lines(pts + 0.5, color=int_to_color(ind), line_width=2, affine=self.affine)
                visulizer.add_lines(smoothed_pts+0.5, color=int_to_color(ind*2), line_width=2, affine=self.affine)
                # visulizer.add_points(pts_tube+0.5, affine=self.affine)
                continue

            #extract tube seg close to the path
            #get bbox of pts
            min_y, max_y = np.min(pts[:,0]), np.max(pts[:,0])
            min_x, max_x = np.min(pts[:,1]), np.max(pts[:,1])
            min_z, max_z = np.min(pts[:,2]), np.max(pts[:,2])
            #add margin of 5 voxels
            min_y = max(0, min_y-5)
            max_y = min(self.tube_seg.shape[0]-1, max_y+5)
            min_x = max(0, min_x-5)
            max_x = min(self.tube_seg.shape[1]-1, max_x+5)
            min_z = max(0, min_z-5)
            max_z = min(self.tube_seg.shape[2]-1, max_z+5)
            tube_seg_crop = self.tube_seg[min_y:max_y+1, min_x:max_x+1, min_z:max_z+1]
            pts_crop = pts - np.array([min_y, min_x, min_z])
            #fill pts_crop in a np array
            pts_mask = np.zeros_like(tube_seg_crop, dtype=np.uint8)
            pts_mask[pts_crop[:,0], pts_crop[:,1], pts_crop[:,2]] = 1
            #dilate pts_mask
            max_r = int(np.ceil(np.max(radii)))
            pts_mask = binary_dilation(pts_mask, structure=np.ones((max_r,max_r,max_r)))
            tube_near_path = tube_seg_crop * pts_mask
            tube_near_path = np.logical_or(tube_near_path, pts_mask)
            pts_tube = np.argwhere(tube_near_path)
            pts_tube = pts_tube + np.array([min_y, min_x, min_z])

            #sort pts_tube according to pts
            nbrs = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(pts)
            distances, indices = nbrs.kneighbors(pts_tube)
            pts_tube = pts_tube[np.argsort(indices[:,0])]

            #append first and last point of pts to pts_tube to ensure endpoints are included
            #pts_tube = np.vstack([pts[0], pts_tube])
            #pts_tube = np.vstack([pts[-1], pts_tube])

            start_ind = np.argmin(np.linalg.norm(pts_tube - pts[0], axis=1))
            end_ind = np.argmin(np.linalg.norm(pts_tube - pts[-1], axis=1))
            if start_ind < end_ind:
                pts_tube = pts_tube[start_ind:end_ind+1]

            weights = np.ones(len(pts_tube))
            weights[0] = 15
            weights[-1] = 15
            smoothed_pts = self.smooth_pts_with_spline(pts_tube, np.max(3*radii)**2, len(pts)//2, weights)

            # Interpolate radii along the smoothed points
            rad_inds = np.linspace(0, 1, len(radii))
            interp_inds = np.linspace(0, 1, num_points)
            interp_radii = np.interp(interp_inds, rad_inds, radii)

            refined_path = [(y, x, z, r) for (y, x, z), r in zip(smoothed_pts, interp_radii)]
            refined_paths.append(refined_path)

            #if ind>-9 and ind<29999999:
            #visulizer.add_lines(pts+0.5, color=int_to_color(ind), line_width=2, affine=self.affine)
            visulizer.add_lines(smoothed_pts+0.5, color=int_to_color(ind*2), line_width=2, affine=self.affine)
            #visulizer.add_points(pts_tube+0.5, affine=self.affine)

        #create point cloud of original and smoothed path and visualize
        # all_pts = np.zeros((0,3))
        # all_smoothed_pts = np.zeros((0,3))
        # for path, refined_path in zip(self.paths, refined_paths):
        #     all_pts = np.vstack([all_pts, np.array(path)[:,:3]])
        #     all_smoothed_pts = np.vstack([all_smoothed_pts, np.array(refined_path)[:,:3]])
        # pcd_orig = o3d.geometry.PointCloud()
        # pcd_orig.points = o3d.utility.Vector3dVector(all_pts)
        # pcd_orig.paint_uniform_color([1, 0, 0])
        # pcd_smooth = o3d.geometry.PointCloud()
        # pcd_smooth.points = o3d.utility.Vector3dVector(all_smoothed_pts)
        # pcd_smooth.paint_uniform_color([0, 1, 0])
        # #o3d.visualization.draw_geometries([pcd_orig, pcd_smooth])

        junctions_pts = np.argwhere(junction_map)+0.5
        visulizer.add_points(junctions_pts, color=(0,0,1), point_size=9, affine=self.affine)
        visulizer.add_mesh(self.tube_seg,opacity=0.4, color=(1.0,0,0), affine=self.affine)
        visulizer.show()


        self.paths = refined_paths
        return refined_paths

    def split_paths_at_junctions(self, junctions_map):
        """
        Split paths at junction points.

        Args:
            junctions_map (ndarray, shape=(Y,X,Z)): binary map, 1 at junction voxels

        Returns:
            list of split paths, where each path is a list of tuples (y,x,z,radius)
        """
        if self.paths is None:
            raise ValueError("Paths have not been computed yet. Please run the 'run' method first.")

        split_paths = []

        for path in self.paths:
            current_subpath = []
            for y, x, z, r in path:
                current_subpath.append((y, x, z, r))
                if junctions_map[y, x, z]:
                    if len(current_subpath) > 1:
                        split_paths.append(current_subpath)
                        current_subpath = [(y, x, z, r)]  # start new subpath
            if len(current_subpath) > 1:
                split_paths.append(current_subpath)

        return split_paths

    def run(self):
        """
        Perform DFS traversal from origins to endpoints in a 3D routes map.

        Args:
            routes_map (ndarray, shape=(Y,X,Z)): binary map, 1 where voxel belongs to route
            parent_map (ndarray, shape=(Y,X,Z,3)): position of parent voxel
            radii_map (ndarray, shape=(Y,X,Z)): radius at each voxel
            origins (ndarray, shape=(Y,X,Z)): binary map, 1 at source voxels
            endpoints (ndarray, shape=(Y,X,Z)): binary map, 1 at target voxels

        Returns:
            list of paths, where each path is a list of tuples (y,x,z,radius)
        """
        H, W, D = self.routes_map.shape

        # ---- Precompute children adjacency ----
        children_dict = {}
        relevant_mask = (self.routes_map > 0) | (self.origins > 0) | (self.endpoints > 0)
        relevant_coords = np.argwhere(relevant_mask)

        for y, x, z in relevant_coords:
            py, px, pz = self.parent_map[y, x, z].astype(int)
            if py == y and px == x and pz == z:
                continue  # no parent
            if self.endpoints[py, px, pz]:
                continue  # parent is endpoint - stop
            if px==0 and py==0 and pz==0:
                continue #invalid parent
            if self.routes_map[py, px, pz]==0 and self.origins[py, px, pz]==0 and self.endpoints[py, px, pz]==0:
                raise ValueError(f'Parent {py, px, pz} of {y, x, z} is not in routes_map, origins or endpoints')

            if 0 <= py and py < H and 0 <= px and px < W and 0 <= pz and pz < D:
                children_dict.setdefault((py, px, pz), []).append((y, x, z))

        #fill junction map. Junctions are points with more than 1 child
        junctions_map = np.zeros_like(self.routes_map, dtype=np.uint8)
        for (py, px, pz), children in children_dict.items():
            if len(children) > 1:
                junctions_map[py, px, pz] = 1

        #save junctions map for debug
        save_nifti_np(junctions_map, self.affine, None, 'C:/Users/Arie/Desktop/mdt_lungs/nii/1.2.826.0.1.3680043.8.498.12414097124651227010089948057629528373/junctions_map.nii.gz')


        #count junctions - number of children >1
        #print(sum([len(v)>1 for k, v in children_dict.items()]))

        origin_coords = np.argwhere((self.origins > 0) & (self.routes_map > 0))
        paths = []

        # ---- Launch DFS from each origin ----
        added_to_paths_map = np.zeros_like(self.routes_map, dtype=bool)
        origins_center = np.mean(origin_coords,axis=0)
        # coord_vox = np.array([origins_center[1], origins_center[0], origins_center[2], 1.0])
        # coord_world = self.affine @ coord_vox
        # origins_center[1], origins_center[0], origins_center[2] = coord_world[:3]

        r = 1
        vtn_root = VolumeTreeNode(ind=len(self.vtn_list), zyx_vox=(origins_center[0], origins_center[1], origins_center[2]), radius=r)



        self.vtn_list.append(vtn_root)
        for oy, ox, oz in origin_coords:
            self._dfs(vtn_root, (oy, ox, oz), [], added_to_paths_map, children_dict, self.radii_map, self.endpoints, paths)


        voxel_size = np.sqrt((self.affine[:3, :3] ** 2).sum(axis=0))
        #voxel_size=voxel_size[[2,1,0]].tolist()
        shape = np.array(self.routes_map.shape)
        #shape = shape[[2,0,1]].tolist()
        self.volume_tree = VolumeTree(nodes= self.vtn_list, shape=shape, voxel_size=voxel_size)

        self.paths = paths
        #save_nifti_np(self.paths_to_volume(), self.affine, None, 'C:/Users/Arie/Desktop/mdt_lungs/nii/1.2.826.0.1.3680043.8.498.12414097124651227010089948057629528373/paths_to_volume.nii.gz')
        self.paths = self.split_paths_at_junctions(junctions_map)
        #self.paths = self.refine_paths_with_spline(junctions_map)
        self.paths = self.subsample_routes()


        return paths, junctions_map

    def paths_to_volume(self):
        paths_img = np.zeros_like(self.routes_map, dtype=np.uint8)
        for i, p in enumerate(self.paths):
            # print(f"Path {i+1} (length {len(p)}):")
            # print(p)

            # Mark path in paths_img
            for y, x, z, r in p:
                paths_img[int(y), int(x), int(z)] = 1 + (i % 254)  # avoid 0 and 255
                # paths_img[y, x, z] = paths_img[y, x, z]+1
        return paths_img

# Example usage
def main():
    #root_folder = Path('C:/Users/Arie/Desktop/mdt_lungs/nii/1.2.826.0.1.3680043.8.498.12414097124651227010089948057629528373')
    #root_folder = Path('C:/Users/Arie/Desktop/mdt_lungs/nii/test_mdt_graph_conversion')
    root_folder = Path('C:/git/gfxEngine/medGfxEngine/volumes/shared/1/')

    routes_path = root_folder / 'paths.nii.gz'
    radii_path = root_folder / 'dist_from_boundary.nii.gz'
    parent_path = root_folder / 'parent_img.nii.gz'
    origins_path = root_folder / 'target_map.nii.gz'
    endpoints_path = root_folder / 'endpoints.nii.gz'
    #tube_seg_path = root_folder / 'vessels_seg_fixed.nii.gz'
    #tube_seg_path = root_folder / 'vessels_seg.nii.gz'
    tube_seg_path = root_folder / 'pred.nii.gz'

    routes_map, affine, header = load_nifti_np(routes_path, IAL_orientation=True)
    radii_map, _, _ = load_nifti_np(radii_path, IAL_orientation=True)
    parent_map, _, _ = load_nifti_np(parent_path, IAL_orientation=True)
    origins, _, _ = load_nifti_np(origins_path, IAL_orientation=True)
    endpoints, _, _ = load_nifti_np(endpoints_path, IAL_orientation=True)
    tube_seg, _, _ = load_nifti_np(tube_seg_path, IAL_orientation=True)
    tube_seg = tube_seg==2


    start_time = time.time()
    route_mapper = routes_map_to_routes_list(routes_map, parent_map, radii_map, origins, endpoints, tube_seg, affine)
    paths, junction_map = route_mapper.run()
    #route_mapper.save_branches(root_folder / 'skeleton_graph_128.graph')
    route_mapper.volume_tree.write(root_folder/'skeleton_graph_128.graph')
    print(f"DFS completed in {time.time() - start_time:.2f} seconds")

    paths_img = route_mapper.paths_to_volume()
    #route_mapper.visualize_route()
    # paths_img = np.zeros_like(routes_map, dtype=np.uint8)
    # for i, p in enumerate(paths):
    #     #print(f"Path {i+1} (length {len(p)}):")
    #     #print(p)
    #
    #     # Mark path in paths_img
    #     for y, x, z, r in p:
    #         paths_img[y, x, z] = 1 + (i % 254)  # avoid 0 and 255
    #         #paths_img[y, x, z] = paths_img[y, x, z]+1

    debug_img = tube_seg.copy()
    debug_img[paths_img>0] = 2
    debug_img[junction_map>0] = 3
    save_nifti_np(debug_img, affine, header, root_folder / 'debug_routes_map.nii.gz')


    dilated_origins = binary_dilation(origins, structure=np.ones((3, 3, 3)))
    diff_img = np.abs((paths_img>0).astype(np.int8) - (routes_map>0).astype(np.int8))*(dilated_origins==0)
    print('[sanity check] diff_img should be 0. Actual value', np.sum(diff_img))
    save_nifti_np(paths_img, affine, header, root_folder / 'extracted_paths.nii.gz')

    #sanity check - compare paths to paths_ref
    paths_ref, _, _ = load_nifti_np(root_folder / 'extracted_paths_ref.nii.gz')
    diff = np.linalg.norm((paths_img>0).astype('uint8') - (paths_ref>0).astype('uint8'))
    print("Difference from reference paths:", diff)


def ctvolume_file_to_nifti_IAL_file(ctvolume_path, output_path):
    """
    Load a ctvolume with CTVolumeDataLoader and save as NIfTI whose affine
    encodes IAL orientation (first axis -> Inferior, second -> Anterior,
    third -> Left). Assumes world axes are RAS and 'origin' is world
    coordinate of voxel (0,0,0).

    Args:
        ctvolume_path (str): path to ctvolume (input for CTVolumeDataLoader.load).
        output_path (str|None): path to save .nii.gz. If None, creates ctvolume_IAL.nii.gz
    """
    # load
    ctvol = CTVolumeDataLoader.load(ctvolume_path)
    volume = ctvol.volume
    spacing = np.asarray(ctvol.voxel_size)
    origin  = np.asarray(ctvol.origin)


    # Define IAL unit directions in RAS coordinates:
    # I = (0, 0, -1)  (inferior = -superior)
    # A = (0, 1,  0)  (anterior = +Y)
    # L = (-1,0,  0)  (left = -right)
    i_dir = np.array([0.0, 0.0, -1.0])
    j_dir = np.array([0.0, 1.0,  0.0])
    k_dir = np.array([-1.0,0.0,  0.0])

    # Build affine: columns are voxel axis vectors scaled by spacing
    affine = np.eye(4, dtype=float)
    affine[:3, 0] = i_dir * spacing[0]   # voxel i -> world
    affine[:3, 1] = j_dir * spacing[1]   # voxel j -> world
    affine[:3, 2] = k_dir * spacing[2]   # voxel k -> world
    affine[:3, 3] = origin

    hdr = nib.Nifti1Header()
    hdr.set_data_dtype(volume.dtype)
    nifti_img = nib.Nifti1Image(volume, affine, header=hdr)

    nib.save(nifti_img, output_path)
    print(f"Saved NIfTI (IAL affine) to: {output_path}")

def save_ctvolume_as_nifti_IAL(ctvol, output_path):
    """
    Load a ctvolume with CTVolumeDataLoader and save as NIfTI whose affine
    encodes IAL orientation (first axis -> Inferior, second -> Anterior,
    third -> Left). Assumes world axes are RAS and 'origin' is world
    coordinate of voxel (0,0,0).

    Args:
        ctvolume_path (str): path to ctvolume (input for CTVolumeDataLoader.load).
        output_path (str|None): path to save .nii.gz. If None, creates ctvolume_IAL.nii.gz
    """
    # load
    volume = ctvol.volume
    spacing = np.asarray(ctvol.voxel_size)
    origin  = np.asarray(ctvol.origin)


    # Define IAL unit directions in RAS coordinates:
    # I = (0, 0, -1)  (inferior = -superior)
    # A = (0, 1,  0)  (anterior = +Y)
    # L = (-1,0,  0)  (left = -right)
    i_dir = np.array([0.0, 0.0, -1.0])
    j_dir = np.array([0.0, 1.0,  0.0])
    k_dir = np.array([-1.0,0.0,  0.0])

    # Build affine: columns are voxel axis vectors scaled by spacing
    affine = np.eye(4, dtype=float)
    affine[:3, 0] = i_dir * spacing[0]   # voxel i -> world
    affine[:3, 1] = j_dir * spacing[1]   # voxel j -> world
    affine[:3, 2] = k_dir * spacing[2]   # voxel k -> world
    affine[:3, 3] = origin

    hdr = nib.Nifti1Header()
    hdr.set_data_dtype(volume.dtype)
    nifti_img = nib.Nifti1Image(volume, affine, header=hdr)

    nib.save(nifti_img, output_path)
    print(f"Saved NIfTI (IAL affine) to: {output_path}")

def save_ctvolume_from_data(volume, voxel_size, origin, output_path):
    """
    Creates a CTVolumeData instance, fills it with the given data, and saves it.

    Args:
        volume (np.ndarray): The 3D image volume.
        voxel_size (array-like): [sx, sy, sz] voxel spacing.
        origin (array-like): [ox, oy, oz] world origin.
        output_path (str): Path to save the ctvolume file.

    Returns:
        str: Path to saved ctvolume.
    """
    ctvol = CTVolumeDataLoader(volume=volume, voxel_size=tuple(voxel_size), origin=tuple(origin))
    ctvol.save(output_path)
    print(f"Saved ctvolume to: {output_path}")
    return output_path

if __name__ == "__main__":

    ctvol = CTVolumeDataLoader.load('C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume')
    ctvol2 = CTVolumeDataLoader(volume=ctvol.volume, voxel_size=ctvol.voxel_size, origin=ctvol.origin)
    #ctvol2 = ctvol
    ctvol2.save('C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume2')
    write_ctvolume('C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume2_2', ctvol.volume, None, voxel_size=ctvol.voxel_size, origin=ctvol.origin)

    ctvol2 = CTVolumeDataLoader.load('C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume2')
    ctvol2_2 = CTVolumeDataLoader.load('C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume2_2')

    volume2_3, affine2_3 = read_ctvolume('C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume2_2')
    print(ctvol.origin)
    print(ctvol2.origin)
    #
    #
    #
    # nii_path = "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume.nii.gz"
    # img = nib.load(nii_path)
    # data = img.get_fdata()
    # affine = img.affine
    #
    # # --- Determine current orientation ---
    # current_ornt = io_orientation(affine)
    #
    # # --- Define target orientation (SAR = Superior–Anterior–Right) ---
    # target_ornt = axcodes2ornt(('I', 'A', 'L'))
    #
    # # --- Compute the transform from current to target orientation ---
    # transform = nib.orientations.ornt_transform(current_ornt, target_ornt)
    #
    # # --- Apply orientation transform to the data ---
    # reoriented_data = apply_orientation(data, transform)
    #
    # # --- Compute new affine ---
    # new_affine = affine @ inv_ornt_aff(transform, data.shape)
    # new_spacing = np.sqrt((new_affine[:3, :3] ** 2).sum(axis=0))
    # new_origin = new_affine[:3, 3]
    # print("New Spacing:", new_spacing)
    # print("New Origin:", new_origin)
    #
    #
    # ctvol = CTVolumeDataLoader.load('C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume')
    # ctvolume_volume = ctvol.volume
    # ctvolume_spacing = ctvol.voxel_size
    # ctvolume_origin = ctvol.origin
    # print("CTVolume Spacing:", ctvolume_spacing)
    # print("CTVolume Origin:", ctvolume_origin)
    #
    # diff = np.linalg.norm(reoriented_data-ctvolume_volume)
    # print(diff)
    #
    # #save_ctvolume_as_nifti_IAL('C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume', 'C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume_IAL.nii.gz')
    # #save_ctvolume_from_data(reoriented_data.astype(ctvolume_volume.dtype), new_spacing, new_origin, 'C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume_export')
    #
    #
    # #test save ctvolume as nifti, loading, saving as ctvolume again, loading both and comparing
    # ctvolume_file_to_nifti_IAL_file('C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume', 'C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume_IAL.nii.gz')
    # nii_path = "C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume_IAL.nii.gz"
    # img = nib.load(nii_path)
    # data = np.asanyarray(img.dataobj)
    # affine = img.affine
    # spacing_nii = np.sqrt((affine[:3, :3] ** 2).sum(axis=0))
    # origin_nii = affine[:3, 3]
    # #save_ctvolume_from_data(data, np.sqrt((affine[:3, :3] ** 2).sum(axis=0)), affine[:3, 3], 'C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume_export')
    # save_ctvolume_from_data(ctvolume_volume, ctvolume_spacing, ctvolume_origin, 'C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume_export')
    # ctvol2 = CTVolumeDataLoader.load('C:/git/gfxEngine/medGfxEngine/volumes/shared/1/ctvolume_export')
    # ctvolume2_volume = ctvol2.volume
    # ctvolume2_spacing = ctvol2.voxel_size
    # ctvolume2_origin = ctvol2.origin
    # print("CTVolume Spacing:", ctvolume2_spacing, np.sqrt((affine[:3, :3] ** 2).sum(axis=0)))
    # print("CTVolume Origin:", ctvolume2_origin, affine[:3, 3])
    # print('diff after save/load:', np.linalg.norm(data-ctvolume2_volume))


    main()