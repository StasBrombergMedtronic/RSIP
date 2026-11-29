import cv2 as cv
import numpy as np
from typing import Tuple, Union, List
from scipy.spatial.transform import Rotation 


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

def load_translation_3d(translate: Tuple[float, float, float]) -> np.ndarray:
    t = np.eye(4, dtype=np.float32)
    t[:3, 3] = translate
    return t

def load_scale_3d(scale: Union[float, Tuple[float, float, float]]) -> np.ndarray:
    if np.isscalar(scale):
        scale_vec = (scale, scale, scale, 1)
    else:
        scale_vec = np.append(scale, 1)
    return np.diag(scale_vec)

def rotation_translation_between_sets(points_set_1: np.ndarray, points_set_2: np.ndarray) -> np.ndarray:
    points_set_1_mean = np.mean(points_set_1, axis=1, keepdims=True)
    points_set_2_mean = np.mean(points_set_2, axis=1, keepdims=True)
    points_set_1_normalized = points_set_1 - points_set_1_mean
    points_set_2_normalized = points_set_2 - points_set_2_mean

    # Compute SVD of covariance matrix
    cov_xy = np.dot(points_set_1_normalized, points_set_2_normalized.T)
    u, _, v_t = np.linalg.svd(cov_xy)
    v = v_t.T
    r_ = np.dot(v, u.T)

    # Compute rigid transform
    d = np.eye(3)
    d[2, 2] = np.linalg.det(r_)
    rotation = np.dot(v, np.dot(d, u.T))
    translation = points_set_2_mean - np.dot(rotation, points_set_1_mean)

    transform_matrix = np.eye(4)
    transform_matrix[:3, :3] = rotation
    transform_matrix[:3, 3] = translation.squeeze()

    return transform_matrix

def lg_mat_to_xyz(mat: np.ndarray) -> np.ndarray:
    if len(mat.shape) == 2:
        return mat[:3, 3]
    else:
        return mat[:, :3, 3]

def lg_mat_to_rot(mat: np.ndarray) -> np.ndarray:
    if len(mat.shape) == 2:
        return mat[:3, :3]
    else:
        return mat[:, :3, :3]

def rot_and_trans_to_mat(translation: np.ndarray, rotation: np.ndarray = None):
    if rotation is None:
        rotation = np.eye(4)
    mat = rotation.copy()
    mat[:3, 3] = translation
    return mat

def list_to_xyz(samples: List):
    return lg_mat_to_xyz(np.array(samples))

def apply_3d_transform(samples: np.ndarray, transform: np.ndarray, projective: bool = False) -> np.ndarray:
    # samples shape should be (N, dim)
    if len(samples.shape) == 1:
        samples = samples[np.newaxis,:]

    samples_h = np.pad(samples,[[0,0],[0,1]], 'constant', constant_values=1).T
    samples_transformed_h = transform @ samples_h
    if projective:
        samples_transformed = np.zeros(samples.shape, dtype=np.float64)
        for i in range(3):
            samples_transformed[:, i] = samples_transformed_h[i] / samples_transformed_h[3]
    else:
        samples_transformed = samples_transformed_h[:3,:].T

    samples_transformed = np.squeeze(samples_transformed)
    return samples_transformed

def apply_3d_transform_on_6dof(samples: np.ndarray, transforms: Union[np.ndarray, list]) -> np.ndarray:
    # samples shape should be (N, 4, 4)
    transforms = transforms if isinstance(transforms, np.ndarray) else np.stack(transforms)
    if len(samples.shape) == 2:
        samples = samples[np.newaxis,:]

    samples_transformed = np.zeros(samples.shape, dtype=np.float64)
    for i in range(samples.shape[0]):
        transform = transforms if len(transforms.shape) == 2 else transforms[i]
        sample_transformed = transform @ samples[i]
        samples_transformed[i] = sample_transformed

    samples_transformed = np.squeeze(samples_transformed)
    return samples_transformed

def flip_axis_of_6dof(samples: np.ndarray, axis: int) -> np.ndarray:
    # samples shape should be (N, 4, 4)
    assert isinstance(axis, int) and axis >= 0 and axis <=2, 'axis should be an integer between 0 and 2'

    if len(samples.shape) == 2:
        samples = samples[np.newaxis,:]

    samples_transformed = samples.copy()
    for i in range(samples.shape[0]):
        samples_transformed[i, :3, axis] = -1 * samples_transformed[i, :3, axis]

    samples_transformed = np.squeeze(samples_transformed)
    return samples_transformed

def mat_to_rtvec(pose: np.ndarray) -> Tuple:
    pose_inv = np.linalg.inv(pose)
    rvec = cv.Rodrigues(lg_mat_to_rot(pose_inv))[0]
    tvec = lg_mat_to_xyz(pose_inv)
    return rvec, tvec

def rtvecs_to_mat(rvecs: Union[Tuple,np.ndarray], tvecs: Union[Tuple,np.ndarray]):
    poses = []
    rvecs_list = [rvecs] if isinstance(rvecs, np.ndarray) else list(rvecs)
    tvecs_list = [tvecs] if isinstance(tvecs, np.ndarray) else list(tvecs)
    for rvec, tvec in zip(rvecs_list, tvecs_list):
        poses.append(rtvec_to_mat(rvec, tvec))
    return poses

def rtvec_to_mat(rvec: np.ndarray, tvec: np.ndarray):
    pose = np.eye(4)
    pose[:3,:3] = cv.Rodrigues(rvec)[0]
    pose = rot_and_trans_to_mat(np.squeeze(tvec), pose)
    return np.linalg.inv(pose)


def compare_transforms(transform_a: np.ndarray, transform_b: np.ndarray) -> Tuple[float, List[float]]:
    transform_diff = transform_b @ np.linalg.inv(transform_a)
    rvec, tvec = mat_to_rtvec(transform_diff)
    t_err = np.linalg.norm(tvec)
    deg_err = [float(np.rad2deg(r)) for r in rvec]
    return t_err, deg_err


def is_left_handed_system(pose: np.ndarray) -> bool:
    return np.sign(np.dot(np.cross(pose[:3,0], pose[:3,1]), pose[:3,2])) == -1


def init_pose_from_rot_and_xyz(rot: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    pose_3d = np.eye(4)
    pose_3d[:3, :3] = rot
    pose_3d[:3, 3] = xyz
    return pose_3d


def get_angle_axis(rot_diff: np.ndarray) -> Tuple[float, np.ndarray]:
    rot_diff_r = Rotation.from_matrix(rot_diff)
    rotvec = rot_diff_r.as_rotvec()
    angle = np.linalg.norm(rotvec)
    axis = rotvec / angle if angle > 0 else np.array([1.0, 0.0, 0.0])  # Default axis
    return angle, axis


def get_interpolated_rot(start_rot: np.ndarray, end_rot: np.ndarray, ratio: float) -> np.ndarray:
    rot_diff = end_rot @ np.linalg.inv(start_rot)
    
    # axis-angle representation
    angle, axis = get_angle_axis(rot_diff)
    interpolated_angle = angle * ratio
        
    # Create interpolated rotation using scaled angle
    rot_r = Rotation.from_rotvec(axis * interpolated_angle)
    interpolated_rot = rot_r.as_matrix() @ start_rot

    return interpolated_rot


def get_interpolated_xyz(start_xyz: np.ndarray, end_xyz: np.ndarray, ratio: float) -> np.ndarray:
    return start_xyz * (1 - ratio) + end_xyz * ratio


def points_to_homogeneous(points: np.ndarray) -> np.ndarray:
    assert points.ndim == 2 and "Input points must be of shape (N, ?)"
    return np.hstack((points, np.ones((points.shape[0], 1))))
    

def apply_transform_on_xyzs(xyzs: np.ndarray, transform: np.ndarray) -> np.ndarray:
    points_homogeneous = points_to_homogeneous(xyzs)
    transformed_points = (transform @ points_homogeneous.T).T
    return transformed_points[:, :3] / transformed_points[:, 3:]
