import torch
from flow import VolumeFlow


@torch.no_grad()
def smoke():
    torch.manual_seed(9)
    torch.set_default_dtype(torch.float64)
    atlas = torch.full((1,1,8,8,8), 0.2)
    noise = torch.randn(1,8,4,4,4)
    calls = []

    def probe(t,x):
        calls.append(float(t))
        assert 0 <= t <= 1 and len(calls) <= 32
        assert x.shape == noise.shape and x.dtype == noise.dtype
        return -x, torch.zeros(1,8)

    mid, image, cost = VolumeFlow().sample(probe,noise,atlas,torch.full_like(noise,0.05),32)
    assert calls and image.shape == atlas.shape and mid.shape == cost.shape == noise.shape
    print("Interface OK")


if __name__ == "__main__":
    smoke()
