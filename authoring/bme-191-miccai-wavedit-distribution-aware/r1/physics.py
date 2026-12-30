"""Cross-check the acquisition algebra, active feedback and bypass."""

import sys

sys.path[:0] = ["/workspace", "/tests"]
import torch
from service import Study, encode, decode, fold
from flow import VolumeFlow
from standalone import sample
from reference import truth

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.set_grad_enabled(False)
s = Study("thick", 47062)
f = s.field(0, s.atlas)
x = decode(s.noise)
spectrum = torch.fft.fftn(x, dim=(2, 3), norm="ortho")
for k in range(4):
    block = fold(encode(x))
    block[s.quadrant.expand_as(block) != k] = 0.0
    img = decode(fold(block))
    ref = torch.zeros_like(spectrum)
    ref[:, :, k // 2 :: 2, k % 2 :: 2] = spectrum[:, :, k // 2 :: 2, k % 2 :: 2]
    err = (torch.fft.fftn(img, dim=(2, 3), norm="ortho") - ref).abs().max().item()
    print("parity", k, "independent FFT discrepancy", err)
    assert err < 1e-12

args = (f, s.noise, s.atlas, s.scale, 32)
out = VolumeFlow().sample(*args)
bypass = sample(*args)
errs = [(x - y).abs().max().item() for x, y in zip(out, bypass)]
print("standalone vs integrated strong baseline max discrepancies", errs)
assert max(errs) < 1e-10


def rms(x):
    return x.square().mean().sqrt().item()


m, j, h = truth(f)
v, _ = f(0.9, m, h)
print("sensitivity to history RMS", rms(v - f(0.9, m, h * 0)[0]))
f.depth = 0
print("sensitivity to depth RMS", rms(v - f(0.9, m, h)[0]))
a = s.next_atlas(j, h)
print("condition change RMS", rms(a - s.atlas))
print("sensitivity to past memory RMS", rms(a - s.next_atlas(j, 0 * h)))
