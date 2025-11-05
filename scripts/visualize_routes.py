import numpy as np
import open3d as o3d
from pathlib import Path
import nibabel as nib


def load_nifti(path):
    img = nib.load(path)
    return img.get_fdata(dtype=np.float32), img.affine, img.header


def save_nifti(arr, affine, header, path):
    nib.Nifti1Image(arr, affine, header).to_filename(path)


def subsample_points(coords: np.ndarray,
                     rad_vals: np.ndarray,
                     fraction: float = 0.2,
                     bias_power: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """
    Subsample route points with higher probability for smaller radii.

    Args:
        coords (np.ndarray): (N,3) array of voxel coordinates.
        rad_vals (np.ndarray): (N,) array of radii.
        fraction (float): Fraction of points to keep (0 < fraction ≤ 1).
        bias_power (float): Controls strength of bias toward small radii.
                           - 0.0 → uniform random sampling
                           - 1.0 → weight ~ 1/r
                           - 2.0 → weight ~ 1/r^2 (stronger bias)

    Returns:
        subsampled_coords, subsampled_rad_vals
    """
    n_points = len(coords)
    if n_points == 0:
        return coords, rad_vals

    n_samples = max(1, int(n_points * fraction))

    # Sampling weights: smaller radii → higher probability
    weights = 1.0 / (rad_vals + 1e-6) ** bias_power
    weights /= weights.sum()

    idx = np.random.choice(n_points, n_samples, replace=False, p=weights)
    return coords[idx], rad_vals[idx]


def create_cylinder_between_points(p1, p2, radius):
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


# --------------------------
# Visualize route with tubes
# --------------------------
def visualize_route_tubes_with_ancestors(route_mask: np.ndarray,
                                         radii: np.ndarray,
                                         parent_map: np.ndarray,
                                         fraction: float = 0.1,
                                         bias_power: float = 4.0,
                                         ancestor_steps: int = 5,
                                         min_radius: float = 1e-3):
    """
    Visualize 3D route as tubes connecting each voxel to its ancestor chain
    up to `ancestor_steps` steps using subsampled points.
    """
    coords = np.argwhere(route_mask > 0)
    rad_vals = radii[route_mask > 0]

    # Subsample points
    coords, rad_vals = subsample_points(coords, rad_vals, fraction=fraction, bias_power=bias_power)

    geometries = []

    for i, c in enumerate(coords):
        child_coord = c.copy()
        r_child = max(rad_vals[i], min_radius)  # ensure positive radius
        steps = 0

        while steps < ancestor_steps:
            z, y, x = child_coord.astype(int)
            parent_coord = child_coord + parent_map[z, y, x]

            if np.all(parent_coord == -1):
                break

            parent_coord_int = parent_coord.astype(int)
            r_parent = max(radii[tuple(parent_coord_int)], min_radius)
            radius = float((r_child + r_parent) / 2.0)
            radius = max(radius, min_radius)

            cyl = create_cylinder_between_points(child_coord[::-1], parent_coord_int[::-1], radius)
            if cyl is not None:
                geometries.append(cyl)

            child_coord = parent_coord_int
            r_child = r_parent
            steps += 1

    o3d.visualization.draw_geometries(geometries)



def visualize_route_spheres(route_mask: np.ndarray, radii: np.ndarray, max_points=2000):
    """
    Visualize spheres around route voxels with per-voxel radii.

    Args:
        route_mask (np.ndarray): 3D binary mask (1=route, 0=background).
        radii (np.ndarray): 3D array of radii values (same shape).
        max_points (int): subsample to avoid rendering too many spheres.
    """
    # Get coordinates of route voxels
    coords = np.argwhere(route_mask > 0)
    rad_vals = radii[route_mask > 0]

    # Subsample for efficiency if too many points
    if len(coords) > max_points:
        idx = np.random.choice(len(coords), max_points, replace=False)
        coords = coords[idx]
        rad_vals = rad_vals[idx]

    # Create Open3D geometries
    geometries = []
    for (z, y, x), r in zip(coords, rad_vals):
        if r <= 0:
            continue
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=float(r))
        sphere.translate([float(x), float(y), float(z)])
        sphere.paint_uniform_color([0.1, 0.7, 0.9])  # light blue
        geometries.append(sphere)

    # Visualize
    o3d.visualization.draw_geometries(geometries)


def draw_spheres(points, radii):
    """
    Draw spheres around points with given radii.

    Parameters:
    - points: 3D np.array of shape (Z, Y, X), dtype=bool or 0/1
    - radii: 3D np.array of same shape, radius values at each point

    Returns:
    - volume: 3D np.array of shape (Z, Y, X) with spheres drawn
    """
    assert points.shape == radii.shape, "Points and radii must have the same shape"

    # Initialize output volume
    volume = np.zeros_like(points, dtype=np.uint8)

    # Get coordinates of all points
    zs, ys, xs = np.where(points)

    # Iterate over each point
    for z, y, x in zip(zs, ys, xs):
        r = radii[z, y, x]
        if r <= 0:
            continue

        # Define bounding box for the sphere
        z_min = max(0, int(z - r))
        z_max = min(points.shape[0], int(z + r) + 1)
        y_min = max(0, int(y - r))
        y_max = min(points.shape[1], int(y + r) + 1)
        x_min = max(0, int(x - r))
        x_max = min(points.shape[2], int(x + r) + 1)

        # Generate local coordinates within the bounding box
        zz, yy, xx = np.ogrid[z_min:z_max, y_min:y_max, x_min:x_max]

        # Compute squared distance from the center
        dist_sq = (zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2

        # Draw the sphere
        mask = dist_sq <= r ** 2
        volume[z_min:z_max, y_min:y_max, x_min:x_max][mask] = 1

    return volume


# Example usage
if __name__ == "__main__":
    root_folder = Path('C:/Users/Arie/Desktop/mdt_lungs/nii/case')
    routs_path = root_folder/'paths.nii.gz'
    radii_path  = root_folder / 'dist_from_boundary.nii.gz'
    parent_path = root_folder / 'parent_img.nii.gz'

    route_mask, affine, header = load_nifti(routs_path)
    radii,_,_ = load_nifti(radii_path)
    parent_map,_,_ = load_nifti(parent_path)

    #visualize_route_spheres(route_mask, radii)

    visualize_route_tubes_with_ancestors(route_mask, radii, parent_map)

    reconstructed_vessels = draw_spheres(route_mask>0, radii)
    reconstructed_vessels[route_mask>0]=5
    save_nifti(reconstructed_vessels, affine, header, root_folder / 'reconstructed_vessels.nii.gz')