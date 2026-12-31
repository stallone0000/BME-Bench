import torch
from model.masks import generate_masks
from model.PSG_Encoder import PSG_Encoder
from model.PSG_Decoder import PSG_Decoder

torch.manual_seed(37)
m = torch.stack(generate_masks(5, 3000))
w = torch.randn(2, 3000)
x = torch.randn(1, 5, 3000) * m
with torch.no_grad():
    z = PSG_Encoder().eval()(x, m, w)
    assert z.shape == (2, 5, 2400) and z.dtype == torch.float32
    assert z.isfinite().all()
    y = PSG_Decoder().eval()(z) * m
    assert y.shape == m.shape and y.isfinite().all()
    print("Interface OK")
