import ctypes as ct
import numpy as np
import torch
from torch import nn

_trace = ct.CDLL("/opt/rays.so").trace
_trace.argtypes = (
    [ct.c_bool] + [ct.c_void_p] * 5 + [ct.c_int] * 4 + [ct.c_float] * 2 + [ct.c_void_p]
)


class DRRProject(torch.autograd.Function):
    @staticmethod
    def forward(ctx, volume, camera):
        ctx.camera = camera
        return camera.trace(volume, False)

    @staticmethod
    def backward(ctx, grad_projection):
        return ctx.camera.trace(grad_projection, True), None


class DRRProjector(nn.Module):
    def __init__(
        self,
        volume_shape=(128, 128, 128),
        detector_shape=(128, 128),
        voxel_size=(1.0, 1.0, 1.0),
        pixel_size=(1.5, 1.5),
        step_size=0.1,
        source_to_detector_distance=1500.0,
        isocenter_distance=1000.0,
        source_offset=(0.0, 0.0, 0.0),
        detector_offset=(0.0, 0.0),
        interp="trilinear",
    ):
        super(DRRProjector, self).__init__()

        if np.isscalar(volume_shape):
            volume_shape = (volume_shape,) * 3
        if np.isscalar(detector_shape):
            detector_shape = (detector_shape,) * 2
        if np.isscalar(voxel_size):
            voxel_size = (voxel_size,) * 3
        if np.isscalar(pixel_size):
            pixel_size = (pixel_size,) * 2
        if np.isscalar(source_offset):
            source_offset = (source_offset,) * 3
        if np.isscalar(detector_offset):
            detector_offset = (detector_offset,) * 2

        # intrinsic matrix K
        K = torch.zeros((3, 3))
        K[0, 0] = source_to_detector_distance / pixel_size[0]
        K[1, 1] = source_to_detector_distance / pixel_size[1]
        K[0, 2] = detector_shape[0] / 2.0 - detector_offset[0] / pixel_size[0]
        K[1, 2] = detector_shape[1] / 2.0 - detector_offset[1] / pixel_size[1]
        K[2, 2] = 1.0
        self.register_buffer("K_inv", K.inverse())

        # diag(s)^-1
        voxel_size_inv = torch.zeros((3, 3))
        voxel_size_inv[0, 0] = 1 / voxel_size[0]
        voxel_size_inv[1, 1] = 1 / voxel_size[1]
        voxel_size_inv[2, 2] = 1 / voxel_size[2]
        self.register_buffer("voxel_size_inv", voxel_size_inv)

        self.isocenter_distance = isocenter_distance
        volume_offset = torch.tensor(volume_shape, dtype=torch.float32) * 0.5 - torch.matmul(
            voxel_size_inv, torch.tensor(source_offset)
        )
        self.register_buffer("volume_offset", volume_offset)

        self.volume_shape = torch.tensor(volume_shape, dtype=torch.int32)
        self.detector_shape = torch.tensor(detector_shape, dtype=torch.int32)
        self.voxel_size = torch.tensor(voxel_size)
        self.step_size = torch.tensor([step_size])

        self.interp = interp

    def get_device(self):
        return self.K_inv.device

    @staticmethod
    def create_rotation(theta):
        batch_size = theta.shape[0]
        device = theta.device
        dtype = theta.dtype
        theta_x, theta_y, theta_z = theta[:, 0], theta[:, 1], theta[:, 2]

        rotate_x = torch.zeros(batch_size, 3, 3, dtype=dtype, device=device)
        rotate_x[:, 0, 0] = 1.0
        rotate_x[:, 1, 1] = torch.cos(theta_x)
        rotate_x[:, 1, 2] = -torch.sin(theta_x)
        rotate_x[:, 2, 1] = torch.sin(theta_x)
        rotate_x[:, 2, 2] = torch.cos(theta_x)

        rotate_y = torch.zeros(batch_size, 3, 3, dtype=dtype, device=device)
        rotate_y[:, 0, 0] = torch.cos(theta_y)
        rotate_y[:, 0, 2] = torch.sin(theta_y)
        rotate_y[:, 1, 1] = 1.0
        rotate_y[:, 2, 0] = -torch.sin(theta_y)
        rotate_y[:, 2, 2] = torch.cos(theta_y)

        rotate_z = torch.zeros(batch_size, 3, 3, dtype=dtype, device=device)
        rotate_z[:, 0, 0] = torch.cos(theta_z)
        rotate_z[:, 0, 1] = -torch.sin(theta_z)
        rotate_z[:, 1, 0] = torch.sin(theta_z)
        rotate_z[:, 1, 1] = torch.cos(theta_z)
        rotate_z[:, 2, 2] = 1.0

        return torch.matmul(torch.matmul(rotate_x, rotate_y), rotate_z)

    def rays(self, input_data, transform_param):
        assert input_data.is_cuda, "Only GPU tensors are supported!"

        dtype = input_data.dtype
        device = input_data.device
        voxel_size_inv = self.voxel_size_inv.to(dtype)
        K_inv = self.K_inv.to(dtype)
        volume_offset = self.volume_offset.to(dtype)

        if transform_param is None:
            transform_param = torch.zeros(input_data.shape[0], 6, dtype=dtype, device=device)

        if transform_param.dim() == 2:
            R = DRRProjector.create_rotation(transform_param[:, :3])
            t = -transform_param[:, 3:][..., np.newaxis]
        else:
            R = transform_param[:, :3, :3]
            t = -transform_param[:, :3, 3][..., np.newaxis]
        t[:, 2] = self.isocenter_distance + t[:, 2]

        ray_mat = torch.matmul(voxel_size_inv, torch.matmul(R.transpose(1, 2), K_inv))
        source = volume_offset - torch.matmul(
            voxel_size_inv, torch.matmul(R.transpose(1, 2), t)
        ).squeeze(-1)

        return ray_mat.contiguous(), source.contiguous()

    def setup(self, poses):
        self.n, self.d = int(self.volume_shape[0]), int(self.detector_shape[0])
        assert (
            self.volume_shape.tolist() == [self.n] * 3
            and self.detector_shape.tolist() == [self.d] * 2
        )
        assert self.voxel_size.unique().numel() == 1 and self.interp == "trilinear"
        self.views = len(poses)
        self.mat, self.source = self.rays(poses, poses)
        return self

    def trace(self, x, reverse):
        shape = (self.views, self.d, self.d) if reverse else (self.n,) * 3
        assert x.ndim == 4 and x.shape[1:] == shape and x.dtype == torch.float32
        assert x.is_cuda and x.device == self.mat.device and 0 < len(x) * self.views < 65536
        x = x.contiguous()
        out = x.new_zeros(
            (len(x), self.n, self.n, self.n) if reverse else (len(x), self.views, self.d, self.d)
        )
        sums = torch.zeros_like(out, dtype=torch.long) if reverse else None
        code = _trace(
            reverse,
            x.data_ptr(),
            out.data_ptr(),
            sums.data_ptr() if reverse else None,
            self.mat.data_ptr(),
            self.source.data_ptr(),
            len(x),
            self.views,
            self.n,
            self.d,
            self.step_size.item(),
            self.voxel_size[0].item(),
            torch.cuda.current_stream().cuda_stream,
        )
        if code:
            raise RuntimeError(f"Ray kernel error {code}")
        return out

    def forward(self, volume):
        return DRRProject.apply(volume, self)

    def adjoint(self, projection):
        return self.trace(projection, True)


def camera(n, d, poses):
    return (
        DRRProjector(
            volume_shape=n,
            detector_shape=d,
            voxel_size=3.5,
            pixel_size=3.7,
            step_size=0.65,
            isocenter_distance=780.0,
            source_to_detector_distance=1020.0,
        )
        .to(poses.device)
        .setup(poses)
    )
