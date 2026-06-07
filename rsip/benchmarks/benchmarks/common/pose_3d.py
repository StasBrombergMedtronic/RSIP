import numpy as np
from scipy.spatial.transform import Rotation

from evo.utils.vectors import compute_roll_from_pose
from evo.utils.transforms_3d import load_rotation_3d, apply_transform_on_xyzs


class Pose3D(np.ndarray):
    pose_diff_tol = 0.001

    def __new__(cls, mat4x4: np.ndarray):
        obj = np.asarray(mat4x4).view(cls)
        return obj

    def copy(self) -> "Pose3D":
        return Pose3D(np.array(self))

    @property
    def xyz(self) -> np.ndarray:
        return self[:3, 3]

    @xyz.setter
    def xyz(self, xyz: np.ndarray):
        self[:3, 3] = xyz

    @property
    def rot(self) -> np.ndarray:
        return self[:3, :3]

    @rot.setter
    def rot(self, rot3x3: np.ndarray):
        self[:3, :3] = rot3x3

    def direction(self, axis: int) -> np.ndarray:
        return self[:3, axis]

    @property
    def roll(self):
        return compute_roll_from_pose(self)

    def to_dict(self) -> dict:
        return {"mat": [[float(e) for e in row] for row in self]}

    @classmethod
    def init_from_dict(cls, d: dict) -> "Pose3D":
        mat4x4 = np.array(d["mat"], dtype=np.float32)
        return Pose3D(mat4x4)

    @property
    def z(self) -> float:
        return self[2, 3]
    
    @property
    def z_vec(self) -> np.ndarray:
        return self.direction(2)

    def rotate_around_axis(self, axis: int, angle_deg: float):
        rot_mat = load_rotation_3d(self.direction(axis), angle_deg, homogenous=False).astype(np.float32)
        self.rot = rot_mat @ self.rot

    def translate_along_axis(self, axis: int, delta: float):
        direction = self.direction(axis)
        self.xyz += direction * delta
    
    def is_same(self, pose: 'Pose3D'):
        return np.allclose(self, pose, atol=self.pose_diff_tol)

    def change_pose(self, translation: np.ndarray, angles: np.ndarray) -> "Pose3D":
        cpy = self.copy()
        rot_mat = (Rotation.from_euler('xyz', angles, degrees=True)).as_matrix()
        cpy.xyz += translation
        cpy.rot = rot_mat @ cpy.rot
        return cpy

    def points3d_in_pose_coords(self, points3d: np.ndarray) -> np.ndarray:
        world_to_cam = np.linalg.inv(self)
        return apply_transform_on_xyzs(points3d, world_to_cam)
    
    def points3d_in_world_coords(self, points3d: np.ndarray) -> np.ndarray:
        return apply_transform_on_xyzs(points3d, self)

    def find_closest_by_distance(self, poses_arr: np.ndarray) -> tuple["Pose3D", int]:
        translation = np.asarray(self, dtype=np.float32)[:3, 3]
        db_translations = poses_arr[:, :3, 3].astype(np.float32)
        distances = np.linalg.norm(db_translations - translation, axis=1)
        closest_idx = int(np.argmin(distances))
        return Pose3D(poses_arr[closest_idx]), closest_idx

    def flip(self, axis: int) -> "Pose3D":
        flipped = self.copy()
        flipped[:3, axis] *= -1
        return flipped
