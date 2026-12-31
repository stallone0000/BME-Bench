"""Interface check only. No quality estimates."""

import torch
from encoder import tokenize, encode
from heads import decode

torch.manual_seed(0)
shape = (1, 2, 8, 32, 32)
data = torch.ones(shape, device="cuda", dtype=torch.complex64)
missing = torch.ones_like(data, dtype=torch.bool)
missing[..., 14:19] = False
data[missing] = 0
tokens = tokenize(data, missing)
assert tokens[0].shape == (1, 80, 64)
assert tokens[1].shape == (1, 80)
try:
    result = decode(encode(*tokens))
except NotImplementedError as error:
    print("Line interface OK. Pending", error)
else:
    assert type(result) is tuple and len(result) == 3
    for tensor, dtype in zip(result, (torch.float32, torch.float32, torch.complex64)):
        assert tensor.shape == shape and tensor.dtype == dtype and tensor.is_cuda
        assert torch.isfinite(tensor).all()
    print("Output schema OK")
