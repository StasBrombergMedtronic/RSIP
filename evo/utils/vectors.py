import numpy as np


def unit_vector(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    eps = np.finfo(vector.dtype).eps if np.issubdtype(vector.dtype, np.floating) else np.finfo(vector.astype(float).dtype).eps
    norm = norm if norm > eps else eps
    return vector / norm


def compute_angle_sign(object_y_vec: np.ndarray, object_z_vec: np.ndarray, reference_y: np.ndarray, eps: float = 0.00001):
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

    y_axis_projected_on_sensor_yx = y_axis - np.dot(y_axis, sensor_z_axis) * sensor_z_axis
    y_axis_projected_on_sensor_yx = unit_vector(y_axis_projected_on_sensor_yx)

    cos_roll = np.dot(sensor_y_axis, y_axis_projected_on_sensor_yx)
    cos_roll = np.clip(cos_roll, -1, 1)
    sensor_roll_abs = np.rad2deg(np.arccos(cos_roll)).item()

    roll_sign = compute_angle_sign(sensor_y_axis, sensor_z_axis, y_axis_projected_on_sensor_yx, eps)
    sensor_roll = roll_sign * sensor_roll_abs
    return sensor_roll