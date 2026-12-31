# Modified for sparse cine input, batched adjacent pairs and a compact frozen prior.
import torch
import numpy as np
from torch import nn
from prior import frozen, BETAS
from sampler import SpacedSampler


class Volume(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = frozen()
        self.vae = self.net.codec
        self.scale_factor = 1.

    def recover(self, k, shot, sigma):
        """Replace this acquisition front end. Return CPU float32 [S,T,H,W]."""
        img = np.fft.ifft2(k.astype(np.complex128), axes=(-2, -1), norm="ortho").real
        out = np.clip(img.mean(axis=0), 0.0, 1.0).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(out))

    @torch.no_grad()
    def vae_encode(self, image: torch.Tensor, sample: bool=True) -> torch.Tensor:
        temp = self.vae.encode_stage_2_inputs(image)
        return temp * self.scale_factor

    @torch.no_grad()
    def vae_decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.vae.decode_stage_2_outputs(z / self.scale_factor)

    def prepare_condition(self, x):
        prev, next = x['prev'], x['next']
        return dict(c_img=torch.cat([prev, next], dim=1))

    def forward(self, x, t, *args, cond=None, **kwargs):
        return self.net(x, t, cond)

    @torch.no_grad()
    def upsample(self, sa, sampler, interpolator, device, scale=2, steps=4,
                 strength=1, clip_denoised=False):
        for level in range(scale):
            b, c, s, h, w = sa.shape
            # Batch all adjacent cine pairs at this resolution.
            img1, img2 = sa[:,:,:-1], sa[:,:,1:]
            pair, xt = interpolator(img1, img2, level)
            shape = ((s-1)*b, 2, h, w)
            check(pair, shape)
            check(xt, (shape[0], 3, h//2, w//2), -10, 10)
            cond_current = dict(current=None, prev=pair[:,0:1], next=pair[:,1:2])
            cond_current = self.prepare_condition(cond_current)
            x0_pred = sampler.ddim_sample(self, device, steps=steps, batch_size=len(xt),
                x_size=xt.shape[1:], cond=cond_current, uncond=None, cfg_scale=1.0,
                cond_fn=None, x_T=xt, clip_denoised=clip_denoised, strength=strength)
            x0_pred = self.vae_decode(x0_pred["out"])
            x0_pred = x0_pred.view(b, s-1, c, h, w).transpose(1,2).clamp(0,1)
            heart = []
            for i in range(s - 1):
                heart.append(sa[:,:,i, ...].unsqueeze(2))
                heart.append(x0_pred[:,:,i, ...].unsqueeze(2))
            heart.append(sa[:,:,-1, ...].unsqueeze(2))
            sa = torch.cat(heart, dim=2)
        return sa


def check(x, shape, low=0, high=1):
    if (type(x) is not torch.Tensor or x.dtype != torch.float32 or
        x.device.type != 'cpu' or tuple(x.shape) != shape or
        not torch.isfinite(x).all() or x.min()<low or x.max()>high):
        raise ValueError(f"expected finite CPU float32 {shape} in [{low},{high}]")


@torch.no_grad()
def reconstruct(k, shot, sigma):
    from general import CineInterpolator
    model = Volume().eval()
    anchors = model.recover(k, shot, sigma)
    check(anchors, k.shape[1:])
    sa = anchors.clone().transpose(0,1)[:,None]
    dense = model.upsample(sa, SpacedSampler(BETAS), CineInterpolator(), "cpu")
    out = dense[:,0].transpose(0,1).contiguous()
    check(out, (4*len(anchors)-3, *k.shape[2:]))
    if not torch.equal(out[::4], anchors):
        raise ValueError("anchor changed")
    return out
