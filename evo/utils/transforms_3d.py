import numpy as np
from typing import Tuple, Union


def load_rotation_3d(axis: Union[np.ndarray, Tuple[float, float, float]], degree: float, homogenous: bool = True) -> np.ndarray:
    magnitude = np.linalg.norm(axis)

    result_mat_dim = 4 if homogenous else 3
    result = np.identity(result_mat_dim)

    if magnitude < np.finfo(np.float32).eps:
        return result

    angle = degree * np.pi / 180
    axis = axis / magnitude
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    result[:3,:3] =  result[:3,:3] + np.sin(angle) * k + (1 - np.cos(angle)) * np.dot(k, k)

    return result


def points_to_homogeneous(points: np.ndarray) -> np.ndarray:
    assert points.ndim == 2 and "Input points must be of shape (N, ?)"
    return np.hstack((points, np.ones((points.shape[0], 1))))


def apply_transform_on_xyzs(xyzs: np.ndarray, transform: np.ndarray) -> np.ndarray:
    points_homogeneous = points_to_homogeneous(xyzs)
    transformed_points = (transform @ points_homogeneous.T).T
    return transformed_points[:, :3] / transformed_points[:, 3:]
