import numpy as np
from typing import Tuple, List
from numpy.typing import ArrayLike

from evo.utils.transforms_3d import load_translation_3d, apply_3d_transform, load_rotation_3d


def unit_vector(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    eps = np.finfo(vector.dtype).eps if np.issubdtype(vector.dtype, np.floating) else np.finfo(vector.astype(float).dtype).eps
    norm = norm if norm > eps else eps
    return vector / norm


def angle_between_vectors(vec1: np.ndarray, vec2: np.ndarray, unit: str = 'deg') -> float:
    vec1 = unit_vector(vec1)
    vec2 = unit_vector(vec2)
    dot_value = np.dot(vec1, vec2)
    dot_value = np.clip(dot_value, -1, 1)
    angle = np.arccos(dot_value)
    if unit == 'deg':
        angle = angle * 180 / np.pi
    return angle


def angle_between_vec_and_vec_array(vec: np.ndarray, vecs: np.ndarray, vec_dim: int, unit: str = 'deg'):
    if vecs.shape == (vec_dim,):
        return angle_between_vectors(vec, vecs, unit)
    else:
        vecs1 = vecs / np.tile(np.linalg.norm(vecs, axis=1), (vecs.shape[1], 1)).T
        vec = vec / np.linalg.norm(vec)
        vecs2 = np.tile(vec, (vecs.shape[0], 1))
        angles = np.arccos(np.sum(vecs1 * vecs2, axis=1))
        if unit == 'deg':
            angles = angles * 180 / np.pi
        return angles

def nd_weighted_mean(src: np.ndarray, max_iter: int = 5, min_diff: float = 0.01) -> np.ndarray:
    # assuming src is N x D array
    weights = np.ones(src.shape[0])

    for i in range(max_iter):
        mean_vector = np.average(src, axis=0, weights=weights)
        if i > 0:
            if np.linalg.norm(mean_vector_prev - mean_vector) < min_diff:
                break
        translation_transform = load_translation_3d(-mean_vector)
        err = np.linalg.norm(apply_3d_transform(src, translation_transform), axis=1)
        err_std = np.std(err)
        if err_std < min_diff:
            break
        weights = 1 / np.clip(err, 0.5 * err_std, 10 * err_std)
        weights[weights < 1 / (2 * err_std)] = 0.0
        if np.sum(weights) == 0:
            break
        mean_vector_prev = mean_vector.copy()

    return mean_vector


def compute_angle_sign(object_y_vec: np.ndarray,object_z_vec: np.ndarray, reference_y: np.ndarray, eps: float = 0.00001):
    cross_obj_y_ref_y = np.cross(object_y_vec, reference_y)
    if np.linalg.norm(cross_obj_y_ref_y) <= eps:
        cross_obj_y_ref_y = np.array([0, 0, 1])
    else:
        cross_obj_y_ref_y = unit_vector(cross_obj_y_ref_y)

    cross_ys_dot_obj_z = np.dot(object_z_vec, cross_obj_y_ref_y)
    return -1.0 if (cross_ys_dot_obj_z < 0) else 1.0


def compute_roll_from_pose(pose: np.ndarray, eps: float = 0.00001) -> float:
    y_axis = np.array([0, 1, 0])
    sensor_y_axis, sensor_z_axis = pose[:3, 1], pose[:3, 2]

    # Calculate LG Roll
    y_axis_projected_on_sensor_yx = y_axis - np.dot(y_axis, sensor_z_axis) * sensor_z_axis
    y_axis_projected_on_sensor_yx = unit_vector(y_axis_projected_on_sensor_yx)

    # Compute absolute angle (in degrees) between sensor_y_axis and y_axis_projected_on_sensor_yx
    cos_roll = np.dot(sensor_y_axis, y_axis_projected_on_sensor_yx)
    cos_roll = np.clip(cos_roll, -1, 1)
    sensor_roll_abs = np.rad2deg(np.arccos(cos_roll)).item()

    # Compute angle sign
    roll_sign = compute_angle_sign(sensor_y_axis, sensor_z_axis, y_axis_projected_on_sensor_yx, eps)
    sensor_roll = roll_sign * sensor_roll_abs

    return sensor_roll


def pose_from_zvec_and_roll(zvec: np.ndarray, roll_degree: float, translation: np.ndarray) -> np.ndarray:
    magnitude = np.linalg.norm(zvec)
    if magnitude < np.finfo(np.float32).eps:
        raise ValueError(f"zvec norm cannot be zero")
    zvec = zvec / magnitude

    z_direction = np.array([0, 0, 1], dtype=zvec.dtype)
    ang_degrees = angle_between_vectors(z_direction, zvec)

    z_after_roll = load_rotation_3d(z_direction, roll_degree)
    if ang_degrees == 0:
        z_rotation = np.eye(4)
    elif ang_degrees == 180:
        z_rotation = load_rotation_3d((1,0,0), 180) # rotate by 180 around x-axis
    else:
        orthogonal_vec = np.cross(z_direction, zvec)
        z_rotation = load_rotation_3d(orthogonal_vec, ang_degrees)

    pose = z_rotation @ z_after_roll
    pose[:3, 3] = translation
    return pose


def vectors_intersection(l1_p1: ArrayLike, l1_p2: ArrayLike, l2_p1: ArrayLike, l2_p2: ArrayLike):
    """
    Note: assumes there is intersection
    parametrizing the lines using the following equations:
    x = x_1 + t(x_2 - x_1) | y = y_1 + t(y_2 - y_1) | z = z_1 + t(z_2 - z_1)
    x = x_3 + u(x_4 - x_3) | y = y_3 + u(y_4 - y_3) | z = z_3 + u(z_4 - z_3)

    we look for parameters pair (t,u) such that the 2 lines cross
    t(x2 - x1) - u(x4 - x3) = x3 - x1
    t(y2 - y1) - u(y4 - y3) = y3 - y1
    t(z2 - z1) - u(z4 - z3) = z3 - z1

    """
    intersects = True
    dim = len(l1_p1)
    A = np.stack([[l1_p2[i] - l1_p1[i], l2_p1[i] - l2_p2[i]] for i in range(dim)])

    if np.linalg.matrix_rank(A) != 2:
        intersects = False
        intersection_between_points, intersection_point = False, None
    else:
        b = np.stack([[l2_p1[i] - l1_p1[i]] for i in range(dim)])

        inv_A = np.linalg.pinv(A) if A.shape[0] > 2 else np.linalg.inv(A)
        res = inv_A @ b
        t, u = np.squeeze(res)

        intersection_between_points = bool(0 < t < 1 and 0 < u < 1)
        intersection_point = np.stack([l1_p1[i] + t * (l1_p2[i] - l1_p1[i]) for i in range(dim)])

        if isinstance(l1_p1, Tuple):
            intersection_point = tuple(intersection_point.tolist())
        elif isinstance(l1_p1, List):
            intersection_point = intersection_point.tolist()

    return intersects, intersection_between_points, intersection_point


def is_collinear(v1: np.ndarray, v2: np.ndarray, threshold: float = 0.9) -> bool:
    return abs(np.dot(unit_vector(v1), unit_vector(v2))) > threshold


def rot_mat_from_z_y_directions(z: np.ndarray, y_ref: np.ndarray) -> np.ndarray:
    x = unit_vector(np.cross(y_ref, z))
    y = np.cross(z, x)
    return np.column_stack([x, y, z])

