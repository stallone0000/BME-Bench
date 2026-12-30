"""One interface check. No accuracy assertions."""
import torch
from flow import VolumeFlow


@torch.no_grad()
def smoke():
    torch.set_default_dtype(torch.float64)
    atlas = torch.full((1, 1, 8, 8, 8), 0.2)
    z = torch.zeros(1, 8, 4, 4, 4)
    calls = []

    def field(t, x, history):
        calls.append(float(t))
        assert 0 <= t <= 1 and len(calls) <= 32
        assert history.shape == x.shape == z.shape
        return torch.zeros_like(x), torch.zeros(1, 8)

    field.acquired = torch.zeros_like(z, dtype=torch.bool)
    field.acquired[:, :, :2, :2] = True
    field.observed = z.clone()
    field.carry = z.clone()
    field.encoding = torch.zeros(1, 1, 2, 2, 4, 4, 4)
    field.encoding[..., 0, :] = 0.5
    mid, image, memory = VolumeFlow().sample(field, z, atlas, torch.full_like(z, 0.05), 32)
    assert calls and image.shape == atlas.shape and mid.shape == memory.shape == z.shape
    print("Interface OK")


if __name__ == "__main__":
    smoke()
