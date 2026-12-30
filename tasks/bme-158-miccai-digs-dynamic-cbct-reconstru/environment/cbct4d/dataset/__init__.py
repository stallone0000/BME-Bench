import random
import torch
from cbct4d.dataset.dataset_readers import readNPZScanInfo
from cbct4d.utils.camera_utils import cameraList_from_camInfos


class Scene:
    def __init__(self, source_path: str, data_device: str = "cuda", shuffle: bool = False):
        scene_info = readNPZScanInfo(source_path)
        if shuffle:
            random.shuffle(scene_info.train_cameras)

        class _Args:
            pass

        a = _Args()
        a.data_device = data_device

        self.train_cameras = cameraList_from_camInfos(scene_info.train_cameras, a)
        self.test_cameras = []
        self.scanner_cfg = scene_info.scanner_cfg
        self.scene_scale = scene_info.scene_scale
        self.timestamps = scene_info.timestamps
        self.bbox = torch.stack(
            [
                torch.tensor(self.scanner_cfg["offOrigin"], dtype=torch.float32)
                - torch.tensor(self.scanner_cfg["sVoxel"], dtype=torch.float32) / 2.0,
                torch.tensor(self.scanner_cfg["offOrigin"], dtype=torch.float32)
                + torch.tensor(self.scanner_cfg["sVoxel"], dtype=torch.float32) / 2.0,
            ],
            dim=0,
        )

    def getTrainCameras(self):
        return self.train_cameras

    def getTestCameras(self):
        return self.test_cameras
