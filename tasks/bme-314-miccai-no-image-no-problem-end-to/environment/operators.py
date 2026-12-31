from typing import Optional, Tuple
import numpy as np
import torch
from torch import nn


class PatchEmbed(nn.Module):
    """
    Patch embedding for 3D+t images
    """

    def __init__(
        self,
        im_shape: list[int],
        in_channels: int = 1,
        patch_size: list[int] = [1, 16, 16],
        out_channels: int = 256,
        flatten: bool = True,
        bias: bool = True,
        norm_layer: Optional[nn.Module] = None,
        **kwargs,
    ):
        super().__init__()

        assert len(patch_size) == 3, "Patch size should be 3D"
        assert len(im_shape) == 4, "Image shape should be 4D (S, T, H, W)"
        self.im_shape = im_shape
        self.out_channels = out_channels
        self.flatten = flatten
        self.grid_size = (
            im_shape[0],
            im_shape[1] // patch_size[0],
            im_shape[2] // patch_size[1],
            im_shape[3] // patch_size[2],
        )  # (S, t, h, w)
        self.num_patches = np.prod(self.grid_size)

        self.proj = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=patch_size,
            stride=patch_size,
            bias=bias,
        )
        self.norm = norm_layer(out_channels) if norm_layer else nn.Identity()

    def forward(self, x):
        """
        input: (B, S, T, H, W) or (B, S, C_in, T, H, W)
        output: (B * S, out_channels, t, h, w) or (B, num_patches, out_channels) if flatten is True,
                where num_patches = S * T * H * W / np.prod(patch_size)
        """
        if len(x.shape) == len(self.im_shape) + 1:
            x = x.unsqueeze(2)  # (B, S, 1, T, H, W)
        (B, S, C_in, T, H, W) = x.shape
        x_ = x.reshape(B * S, C_in, T, H, W)  # (B*S, in_channels, T, H, W)
        x_ = self.proj(x_)  # (B*S, out_channels, t, h, w)

        if self.flatten:
            x__ = x_.flatten(start_dim=2)  # (B*S, out_channels, t*h*w)
            x__ = x__.moveaxis(1, -1)  # (B*S, t*h*w, out_channels)
            x_ = x__.reshape(
                x.shape[0], -1, x__.shape[-1]
            )  # (B, S*t*h*w, out_channels)
        else:
            x_ = x_.moveaxis(1, -1)

        x = self.norm(x_)
        return x


def ifft2c_mri(k, axes=(-2, -1)):

    if isinstance(k, np.ndarray):
        x = np.fft.fftshift(
            np.fft.ifft2(np.fft.ifftshift(k, axes=axes), norm="ortho", axes=axes),
            axes=axes,
        )
    elif isinstance(k, torch.Tensor):
        x = torch.fft.fftshift(
            torch.fft.ifft2(torch.fft.ifftshift(k, dim=axes), norm="ortho", dim=axes),
            dim=axes,
        )
    else:
        raise TypeError(
            f"Unsupported input type: {type(k)}. Expected NumPy array or PyTorch tensor."
        )

    return x


def fft2c_mri(img, axes=(-2, -1)):
    is_numpy = isinstance(img, np.ndarray)
    is_tensor = isinstance(img, torch.Tensor)

    if is_numpy:
        k = np.fft.fftshift(
            np.fft.fft2(np.fft.ifftshift(img, axes=axes), norm="ortho", axes=axes),
            axes=axes,
        )
    elif is_tensor:
        k = torch.fft.fftshift(
            torch.fft.fft2(torch.fft.ifftshift(img, dim=axes), norm="ortho", dim=axes),
            dim=axes,
        )
    else:
        raise TypeError(
            f"Unsupported input type: {type(img)}. Expected NumPy array or PyTorch tensor."
        )

    return k


class CLIPLoss(torch.nn.Module):
    """

    Embeddings are taken, L2 normalized and dot product between modalities is calculated to generate a cosine
    similarity between all combinations of subjects in a cross-modal fashion. Tempered by temperature.
    Loss is calculated attempting to match each subject's embeddings between the modalities i.e. the diagonal.
    """

    def __init__(self, temperature: float, lambda_0: float = 0.5) -> None:
        super(CLIPLoss, self).__init__()

        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss(reduction="mean")

        if lambda_0 > 1 or lambda_0 < 0:
            raise ValueError("lambda_0 must be a float between 0 and 1.")
        self.lambda_0 = lambda_0
        self.lambda_1 = 1 - lambda_0

    def forward(self, out0: torch.Tensor, out1: torch.Tensor) -> Tuple:
        # normalize the embedding onto the unit hypersphere
        out0 = nn.functional.normalize(out0, dim=1)
        out1 = nn.functional.normalize(out1, dim=1)

        logits = torch.matmul(out0, out1.T) / self.temperature
        labels = torch.arange(len(out0), device=out0.device)

        loss_0 = self.lambda_0 * self.cross_entropy(logits, labels)
        loss_1 = self.lambda_1 * self.cross_entropy(logits.T, labels)
        loss = loss_0 + loss_1

        return loss, logits, labels
