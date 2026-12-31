from typing import NamedTuple
import numpy as np


mode_id = {
    "parallel": 0,
    "cone": 1,
}


class CameraInfo(NamedTuple):
    uid: int
    t: float
    R: np.ndarray
    T: np.ndarray
    angle: float
    FovY: float
    FovX: float
    image: np.ndarray
    image_path: str
    image_name: str
    width: int
    height: int
    mode: int
    scanner_cfg: dict


class SceneInfo(NamedTuple):
    train_cameras: list
    test_cameras: list
    scanner_cfg: dict
    scene_scale: float
    timestamps: np.ndarray


def angle2pose(DSO, angle):
    """Map gantry angle (radians) to camera-to-world 4x4 pose matrix.

    Sequence of fixed-axis rotations:
      1. Rotate -90 deg about x-axis
      2. Rotate +90 deg about z-axis
      3. Rotate angle about z-axis
    Source position is [DSO * cos(angle), DSO * sin(angle), 0].
    """
    phi1 = -np.pi / 2.0
    R1 = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(phi1), -np.sin(phi1)],
            [0.0, np.sin(phi1), np.cos(phi1)],
        ],
        dtype=np.float64,
    )
    phi2 = np.pi / 2.0
    R2 = np.array(
        [
            [np.cos(phi2), -np.sin(phi2), 0.0],
            [np.sin(phi2), np.cos(phi2), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    R3 = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rot = R3 @ R2 @ R1
    trans = np.array([DSO * np.cos(angle), DSO * np.sin(angle), 0.0], dtype=np.float64)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rot
    transform[:3, 3] = trans
    return transform


def readNPZScanInfo(path):
    """Read a dynamic CBCT scan stored in standardized .npz format.

    Physical units in the .npz file are millimeters (mm) for all lengths and
    dimensionless log readouts for projections. This reader applies no panel correction.
    Normalized world space scales all lengths by scene_scale = 2.0 / max(sVoxel)
    so the reconstruction volume fits in [-1, 1]^3, and scales projections by
    scene_scale so corrected mono integrals match attenuation values in mm^-1.
    """
    data = np.load(path, allow_pickle=False)
    n_voxel = np.asarray(data["nVoxel"], dtype=np.int64)
    d_voxel = np.asarray(data["dVoxel"], dtype=np.float64)
    s_voxel = n_voxel * d_voxel
    n_detector = np.asarray(data["nDetector"], dtype=np.int64)  # [W_u, H_v]
    d_detector = np.asarray(data["dDetector"], dtype=np.float64)  # [du, dv]
    s_detector = n_detector * d_detector
    off_origin = np.asarray(data["offOrigin"], dtype=np.float64)
    off_detector = np.asarray(data["offDetector"], dtype=np.float64)  # [2, Nt]
    mode_str = str(data["mode"].item()) if data["mode"].ndim == 0 else str(data["mode"])

    scanner_cfg = {
        "DSD": float(data["DSD"]),
        "DSO": float(data["DSO"]),
        "nVoxel": n_voxel.tolist(),
        "dVoxel": d_voxel.tolist(),
        "sVoxel": s_voxel.tolist(),
        "nDetector": n_detector.tolist(),
        "dDetector": d_detector.tolist(),
        "sDetector": s_detector.tolist(),
        "offOrigin": off_origin.tolist(),
        "offDetector": off_detector.tolist(),
        "mode": mode_str,
    }

    scene_scale = 2.0 / float(np.max(s_voxel))
    for key_to_scale in [
        "dVoxel",
        "sVoxel",
        "sDetector",
        "dDetector",
        "offOrigin",
        "offDetector",
        "DSD",
        "DSO",
    ]:
        scanner_cfg[key_to_scale] = (
            np.asarray(scanner_cfg[key_to_scale], dtype=np.float64) * scene_scale
        ).tolist()

    angles = np.asarray(data["angles"], dtype=np.float64)
    timestamps = np.asarray(data["timestamps"], dtype=np.float64)
    projs = np.asarray(data["projections"], dtype=np.float32)  # [Nt, H, W]
    nt = int(angles.shape[0])

    FovX = float(np.arctan2(scanner_cfg["sDetector"][0] / 2.0, scanner_cfg["DSD"]) * 2.0)
    FovY = float(np.arctan2(scanner_cfg["sDetector"][1] / 2.0, scanner_cfg["DSD"]) * 2.0)
    mode = mode_id[mode_str]

    train_cam_infos = []
    for i in range(nt):
        c2w = angle2pose(scanner_cfg["DSO"], float(angles[i]))
        w2c = np.linalg.inv(c2w)
        R = np.transpose(w2c[:3, :3])
        T = w2c[:3, 3]
        image = (projs[i] * scene_scale).astype(np.float32)
        train_cam_infos.append(
            CameraInfo(
                uid=i,
                t=float(timestamps[i]),
                R=R,
                T=T,
                angle=float(angles[i]),
                FovY=FovY,
                FovX=FovX,
                image=image,
                image_path="",
                image_name=f"{i:04d}",
                width=int(scanner_cfg["nDetector"][0]),
                height=int(scanner_cfg["nDetector"][1]),
                mode=mode,
                scanner_cfg=scanner_cfg,
            )
        )

    return SceneInfo(
        train_cameras=train_cam_infos,
        test_cameras=[],
        scanner_cfg=scanner_cfg,
        scene_scale=scene_scale,
        timestamps=timestamps.astype(np.float32),
    )
