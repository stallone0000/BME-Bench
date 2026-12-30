import numpy as np
import torch
from torch import nn

from cbct4d.utils.graphics_utils import getWorld2View2, getProjectionMatrix


class Camera(nn.Module):
    def __init__(
        self,
        colmap_id,
        scanner_cfg,
        R,
        T,
        angle,
        mode,
        FoVx,
        FoVy,
        image,
        image_name,
        uid,
        t,
        trans=np.array([0.0, 0.0, 0.0]),
        scale=1.0,
        data_device="cuda",
    ):
        super().__init__()

        self.uid = uid
        self.colmap_id = colmap_id
        self.t = float(t)
        self.R = R
        self.T = T
        self.angle = float(angle)
        self.FoVx = float(FoVx)
        self.FoVy = float(FoVy)
        self.mode = int(mode)
        self.image_name = image_name

        try:
            self.data_device = torch.device(data_device)
        except Exception:
            self.data_device = torch.device("cuda")

        self.original_image = image.to(self.data_device)
        self.image_width = int(self.original_image.shape[2])
        self.image_height = int(self.original_image.shape[1])

        self.trans = trans
        self.scale = scale

        self.world_view_transform = (
            torch.tensor(getWorld2View2(R, T, trans, scale), dtype=torch.float32)
            .transpose(0, 1)
            .to(self.data_device)
            .contiguous()
        )
        self.projection_matrix = (
            getProjectionMatrix(
                fovX=self.FoVx,
                fovY=self.FoVy,
                offDetectorX=float(scanner_cfg["offDetector"][0][colmap_id]),
                offDetectorY=-float(scanner_cfg["offDetector"][1][colmap_id]),
                mode=self.mode,
                scanner_cfg=scanner_cfg,
            )
            .transpose(0, 1)
            .to(self.data_device)
            .contiguous()
        )
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0).bmm(
                self.projection_matrix.unsqueeze(0)
            )
        ).squeeze(0).contiguous()
        self.camera_center = self.world_view_transform.inverse()[3, :3]
