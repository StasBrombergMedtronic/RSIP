import numpy as np
import trimesh
from skimage import measure


# -------- marching cubes --------

def mask_to_mesh(mask: np.ndarray,
                 spacing=(1.0, 1.0, 1.0)) -> trimesh.Trimesh:

    mask_f = mask.astype(np.float32, copy=False)

    verts, faces, normals, values = measure.marching_cubes(
        volume=mask_f,
        level=0.5,
        spacing=spacing
    )

    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


# -------- Taubin smooth --------

def smooth_mesh(mesh, lamb=0.5, nu=-0.53, iterations=10):
    trimesh.smoothing.filter_taubin(mesh,
                                    lamb=lamb,
                                    nu=nu,
                                    iterations=iterations)
    return mesh


# -------- point-in-mesh test --------

def mesh_to_mask_point_in_mesh(mesh: trimesh.Trimesh,
                               shape,
                               spacing=(1.0, 1.0, 1.0)) -> np.ndarray:
    """
    Robustly create a filled mask by testing if each voxel center
    lies inside the surface mesh using ray-intersection parity rule.
    """

    Z, Y, X = shape

    # Generate voxel-center coordinates
    z = (np.arange(Z) + 0.5) * spacing[0]
    y = (np.arange(Y) + 0.5) * spacing[1]
    x = (np.arange(X) + 0.5) * spacing[2]

    zz, yy, xx = np.meshgrid(z, y, x, indexing='ij')
    pts = np.column_stack((zz.ravel(), yy.ravel(), xx.ravel()))

    # --------------- point-in-mesh via ray casting ------------------

    # Build a fast ray intersector
    try:
        rmi = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
    except BaseException:
        rmi = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)

    # Shoot a ray in +X direction
    ray_direction = np.array([1.0, 0.0, 0.0])
    ray_origins = pts

    # Find intersections
    locations, index_ray, _ = rmi.intersects_location(
        ray_origins=ray_origins,
        ray_directions=np.repeat(ray_direction[None, :], len(pts), axis=0)
    )

    # Count intersections for each ray
    counts = np.bincount(index_ray, minlength=len(pts))

    # Odd intersections => inside
    inside = (counts % 2 == 1)

    return inside.reshape(shape)


# -------- Full pipeline --------

def smooth_binary_mask(mask: np.ndarray,
                       spacing=(1.0, 1.0, 1.0),
                       lamb: float = 0.5,
                       nu: float = -0.53,
                       iterations: int = 10):

    mesh = mask_to_mesh(mask, spacing=spacing)
    smooth_mesh(mesh, lamb=lamb, nu=nu, iterations=iterations)
    return mesh_to_mask_point_in_mesh(mesh, mask.shape, spacing)



import numpy as np
from skimage.segmentation import morphological_geodesic_active_contour
from skimage.filters import gaussian
from skimage import img_as_float

def smooth_segmentation_towards_dark(seg, ct, iterations=50, smoothing=2.0, threshold=0.3):
    """
    Smooth a segmentation mask by pulling its boundary toward darker CT regions,
    while preserving connectivity and allowing only minor local adjustments.

    Parameters
    ----------
    seg : np.ndarray
        Binary segmentation mask (2D or 3D).
    ct : np.ndarray
        CT intensities, same shape as seg.
    iterations : int
        Number of active contour iterations (small for minor changes).
    smoothing : float
        Amount of Gaussian smoothing applied before computing edges.
    threshold : float
        Edge indicator threshold (lower = stronger attraction to dark).

    Returns
    -------
    new_seg : np.ndarray
        Smoothed segmentation mask.
    """

    # Normalize CT to [0,1], dark = 1.0 → make edges attractive
    ct_norm = img_as_float(ct)
    ct_norm = (ct_norm - ct_norm.min()) / (ct_norm.max() - ct_norm.min() + 1e-8)

    # Inverse because we want to attract to darker regions
    dark = 1.0 - ct_norm

    # Smooth intensity to get stable gradients
    gimg = gaussian(dark, sigma=smoothing)

    # Compute edge-stopping function (MorphGAC standard)
    # 1 / (1 + |∇I|²)
    eps = 1e-8
    gy, gx, gz = np.gradient(gimg)
    grad_mag2 = gx**2 + gy**2+ gz**2 + eps
    edge_indicator = 1.0 / (1.0 + grad_mag2)

    # Initialize contour from segmentation
    init_levelset = seg.astype(float)

    # Run MorphGAC
    ls = morphological_geodesic_active_contour(
        edge_indicator,
        iterations,  # number of iterations must be positional
        init_level_set=init_levelset,
        smoothing=1,
        balloon=-0.2,
        threshold=threshold
    )

    new_seg = (ls > 0.5).astype(np.uint8)
    return new_seg


import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, generate_binary_structure


def is_simple_point(mask, p, conn=1):
    """
    Check whether changing voxel p would keep topology.
    Uses connectivity-number based digital topology constraints.

    mask : binary ndarray, 2D or 3D
    p : tuple of coordinates
    conn : 1 for 6-connectivity (3D) / 4-connectivity (2D)

    Returns True if the voxel is a simple point.
    """
    ndim = mask.ndim
    struct = generate_binary_structure(ndim, conn)

    # Neighborhood around p
    slices = tuple(slice(pi-1, pi+2) for pi in p)
    N = mask[slices].copy()

    center = (1,)*ndim
    N_orig = N.copy()

    # Switch the point
    N[center] = 1 - N[center]

    # Connected components before & after switching
    # Using dilation on foreground & erosion on background
    before_fg = binary_dilation(N_orig, structure=struct)
    after_fg = binary_dilation(N, structure=struct)

    before_bg = binary_erosion(~N_orig, structure=struct)
    after_bg = binary_erosion(~N, structure=struct)

    # Simple point condition:
    return (before_fg.sum() == after_fg.sum()) and (before_bg.sum() == after_bg.sum())


def smooth_seg_topology_safe(seg, ct, force_weight=1.0, iterations=10):
    """
    Smooth segmentation by pulling boundaries toward darker CT areas,
    strictly preserving topology.

    Parameters
    ----------
    seg : binary ndarray (2D or 3D)
    ct : ndarray, same shape
    force_weight : float, dark-attraction strength
    iterations : int

    Returns
    -------
    seg_new : binary ndarray
    """
    seg = seg.astype(bool)
    ct_norm = (ct - ct.min()) / (ct.max() - ct.min() + 1e-8)

    # 1 = dark attraction (we want to shrink toward dark)
    attraction = (1.0 - ct_norm)

    seg_new = seg.copy()

    ndim = seg.ndim
    struct = generate_binary_structure(ndim, 1)

    for _ in range(iterations):

        # Find boundary voxels
        dil = binary_dilation(seg_new, struct)
        ero = binary_erosion(seg_new, struct)
        boundary = dil ^ ero

        candidates = np.argwhere(boundary)

        for p in candidates:
            p = tuple(p)

            # If moving inward: seg=1 → 0
            if seg_new[p] == 1:
                inward_force = attraction[p] * force_weight

                if inward_force > 0.5:   # threshold: adjust as needed
                    if is_simple_point(seg_new, p):
                        seg_new[p] = 0

            # If moving outward: seg=0 → 1 (rare for dark attraction)
            else:
                outward_force = (1 - attraction[p]) * force_weight

                if outward_force > 0.8:  # outward is more restricted
                    if is_simple_point(seg_new, p):
                        seg_new[p] = 1

    return seg_new.astype(np.uint8)


import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    generate_binary_structure,
    label
)

# ------------------------------------------------------
# CONNECTIVITY STRUCTURES (foreground/background)
# ------------------------------------------------------

def _get_connectivity_structs(ndim):
    """
    Return foreground and background connectivity structures:
    2D: fg 4-connected,  bg 8-connected
    3D: fg 6-connected, bg 26-connected
    """
    if ndim == 2:
        struct_fg = generate_binary_structure(2, 1)  # 4-connectivity
        struct_bg = generate_binary_structure(2, 2)  # 8-connectivity
    elif ndim == 3:
        struct_fg = generate_binary_structure(3, 1)  # 6-connectivity
        struct_bg = generate_binary_structure(3, 3)  # 26-connectivity
    else:
        raise ValueError("Only 2D or 3D arrays supported.")
    return struct_fg, struct_bg


# ------------------------------------------------------
# NEIGHBORHOOD EXTRACTION
# ------------------------------------------------------

def _extract_neighborhood(mask, p, radius=1):
    """
    Extract a local (3x3 or 3x3x3) neighborhood around voxel p.
    Returns the neighborhood and the center index.
    """
    ndim = mask.ndim
    slices = []
    center = []
    for d in range(ndim):
        lo = max(0, p[d] - radius)
        hi = min(mask.shape[d] - 1, p[d] + radius)
        slices.append(slice(lo, hi + 1))
        center.append(p[d] - lo)

    N = mask[tuple(slices)].copy()
    return N, tuple(center)


# ------------------------------------------------------
# TOPOLOGY CHECK — IS SIMPLE POINT?
# ------------------------------------------------------

def _is_simple_flip(seg, p):
    """
    Check if flipping seg[p] preserves topology.

    This uses the classical digital topology rule:
    A point is simple if flipping it does NOT change
    the connected component count of either foreground or background.
    """
    ndim = seg.ndim
    struct_fg, struct_bg = _get_connectivity_structs(ndim)

    # Extract local neighborhood
    N, c = _extract_neighborhood(seg.astype(bool), p, radius=1)

    # Before flip
    fg_before = N
    bg_before = ~fg_before

    n_fg_before, _ = label(fg_before, structure=struct_fg)
    n_bg_before, _ = label(bg_before, structure=struct_bg)

    # After flip
    N_after = fg_before.copy()
    N_after[c] = ~N_after[c]
    fg_after = N_after
    bg_after = ~fg_after

    n_fg_after, _ = label(fg_after, structure=struct_fg)
    n_bg_after, _ = label(bg_after, structure=struct_bg)

    # Simple point: connectivity remains identical
    n_fg_before_count = np.max(n_fg_before)
    n_bg_before_count = np.max(n_bg_before)

    n_fg_after_count = np.max(n_fg_after)
    n_bg_after_count = np.max(n_bg_after)

    return (n_fg_before_count == n_fg_after_count) and \
        (n_bg_before_count == n_bg_after_count)


# ------------------------------------------------------
# NEIGHBORS UTIL
# ------------------------------------------------------

def _neighbors(p, shape):
    """
    Return 4-neighbors (2D) or 6-neighbors (3D) of voxel p.
    """
    ndim = len(shape)
    for d in range(ndim):
        for delta in (-1, 1):
            q = list(p)
            q[d] += delta
            if 0 <= q[d] < shape[d]:
                yield tuple(q)


# ------------------------------------------------------
# MAIN: TOPOLOGY-PROJECTED SNAKE
# ------------------------------------------------------

def topology_projected_snake(
    seg,
    ct,
    num_iters=5,
    lambda_perim=1.0,
    lambda_data=1.0,
    dark_preference=True,
    random_order=True
):
    """
    Topology-preserving segmentation smoothing with dark-intensity attraction.

    Parameters
    ----------
    seg : ndarray (2D or 3D)
        Binary segmentation mask.
    ct : ndarray
        CT image (same shape).
    num_iters : int
        Number of smoothing iterations (small = minor boundary adjustments).
    lambda_perim : float
        Strength of perimeter regularization.
    lambda_data : float
        Strength of data (dark-attraction) term.
    dark_preference : bool
        If True, segmentation prefers DARKER CT regions.
    random_order : bool
        If True, visit boundary voxels in random order (recommended).

    Returns
    -------
    seg_new : ndarray
        Smoothed segmentation (uint8).
    """

    seg = seg.astype(bool)
    ct = ct.astype(float)

    # Normalize CT to [0,1]
    ct_norm = (ct - ct.min()) / (ct.max() - ct.min() + 1e-8)

    # Data term: prefer darker CT inside segmentation
    data = (1.0 - ct_norm) if dark_preference else ct_norm

    seg_new = seg.copy()
    ndim = seg_new.ndim
    struct_fg, _ = _get_connectivity_structs(ndim)

    for it in range(num_iters):
        # Compute boundary voxels
        dil = binary_dilation(seg_new, structure=struct_fg)
        ero = binary_erosion(seg_new, structure=struct_fg)
        boundary_mask = dil ^ ero

        candidates = np.argwhere(boundary_mask)
        if random_order:
            np.random.shuffle(candidates)

        for idx in candidates:
            p = tuple(idx)
            v = seg_new[p]
            v_int = int(v)
            new_int = 1 - v_int  # flip

            # PERIMETER TERM ---------------------------
            k_same = 0
            k_diff = 0
            for q in _neighbors(p, seg_new.shape):
                if int(seg_new[q]) == v_int:
                    k_same += 1
                else:
                    k_diff += 1

            delta_perim = lambda_perim * (k_same - k_diff)

            # DATA TERM --------------------------------
            if v_int == 1:
                # Removing from segmentation
                delta_data = +lambda_data * data[p]
            else:
                # Adding to segmentation
                delta_data = -lambda_data * data[p]

            # TOTAL ENERGY -----------------------------
            delta_E = delta_perim + delta_data

            # Accept only if it reduces energy *and* preserves topology
            if delta_E < 0:
                if _is_simple_flip(seg_new, p):
                    seg_new[p] = bool(new_int)

    return seg_new.astype(np.uint8)