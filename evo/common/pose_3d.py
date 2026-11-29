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

    def is_rigid(self, atol: float = 1e-3) -> bool:
        """True if this is a valid 4x4 rigid transform (R orthonormal, det=+1, finite)."""
        mat = np.asarray(self, dtype=np.float64)
        rigid = mat.shape == (4, 4) and bool(np.all(np.isfinite(mat)))
        if rigid:
            rot = mat[:3, :3]
            rigid = bool(np.allclose(rot.T @ rot, np.eye(3), atol=atol)
                         and np.isclose(np.linalg.det(rot), 1.0, atol=atol)
                         and np.allclose(mat[3, :], [0, 0, 0, 1], atol=atol))
        return rigid

    def position_error(self, other: np.ndarray) -> float:
        """Euclidean distance between the two translations [mm]."""
        return float(np.linalg.norm(np.asarray(self.xyz, dtype=np.float64) - np.asarray(other)[:3, 3]))

    def rotation_error_deg(self, other: np.ndarray) -> float:
        """Geodesic (axis-angle) angle of the relative rotation [deg], in [0, 180]."""
        rel_rot = np.asarray(self.rot, dtype=np.float64) @ np.asarray(other)[:3, :3].T
        cos_angle = (np.trace(rel_rot) - 1.0) / 2.0
        return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))

    @property
    def quaternion_wxyz(self) -> np.ndarray:
        """Rotation as a unit quaternion [qw, qx, qy, qz], with qw >= 0."""
        quat_xyzw = Rotation.from_matrix(np.asarray(self.rot, dtype=np.float64)).as_quat()
        quat_wxyz = np.roll(quat_xyzw, 1)
        return -quat_wxyz if quat_wxyz[0] < 0 else quat_wxyz    # q and -q are the same rotation

    def paired_pose_errors(self, source_poses: np.ndarray,
                           target_poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-PAIR error of this transform, in translation [mm] and rotation [deg]."""
        source_poses = np.asarray(source_poses, dtype=np.float64).reshape(-1, 4, 4)
        target_poses = np.asarray(target_poses, dtype=np.float64).reshape(-1, 4, 4)
        pos_mm, rot_deg = np.zeros(0), np.zeros(0)
        if len(source_poses) and len(source_poses) == len(target_poses):
            mapped = np.asarray(self, dtype=np.float64) @ source_poses
            pos_mm = np.linalg.norm(mapped[:, :3, 3] - target_poses[:, :3, 3], axis=1)
            rel_rot = mapped[:, :3, :3] @ np.swapaxes(target_poses[:, :3, :3], 1, 2)
            cos_angle = (np.trace(rel_rot, axis1=1, axis2=2) - 1.0) / 2.0
            rot_deg = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
        return pos_mm, rot_deg

    @staticmethod
    def average_rotations(rotations: list[np.ndarray]) -> np.ndarray:
        """Chordal L2 mean of rotations: average, then project back onto SO(3)."""
        mean = np.mean([np.asarray(r, dtype=np.float64) for r in rotations], axis=0)
        u_mat, _, vt_mat = np.linalg.svd(mean)
        rot = u_mat @ vt_mat
        if np.linalg.det(rot) < 0:            # reflection -> flip the smallest singular vector
            u_mat[:, -1] *= -1
            rot = u_mat @ vt_mat
        return rot

    @classmethod
    def average_poses(cls, poses: list[np.ndarray]) -> "Pose3D":
        """Consensus pose: mean translation + chordal mean rotation."""
        poses = [np.asarray(p, dtype=np.float64) for p in poses]
        mean_pose = cls(np.eye(4))
        mean_pose.rot = cls.average_rotations([p[:3, :3] for p in poses])
        mean_pose.xyz = np.mean([p[:3, 3] for p in poses], axis=0)
        return mean_pose

    @classmethod
    def pose_spread(cls, poses: list[np.ndarray]) -> tuple[float, float]:
        """RMS spread [mm], [deg] of a set of poses around their consensus; NaN for < 2 poses."""
        pos_rms, rot_rms = float('nan'), float('nan')
        if poses is not None and len(poses) >= 2:
            mean_pose = cls.average_poses(poses)
            pos = [cls(p).position_error(mean_pose) for p in poses]
            rot = [cls(p).rotation_error_deg(mean_pose) for p in poses]
            pos_rms = float(np.sqrt(np.mean(np.square(pos))))
            rot_rms = float(np.sqrt(np.mean(np.square(rot))))
        return pos_rms, rot_rms
