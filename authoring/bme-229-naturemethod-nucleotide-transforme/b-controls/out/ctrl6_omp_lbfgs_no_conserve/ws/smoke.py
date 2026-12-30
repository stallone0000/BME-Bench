from model import make_panel
from layers import MultiHeadAttention
import torch

p = make_panel(1, 'ACCGTANATGCCGTATATTG'*4, [[1],[3],[4]], [(1,5),(22,27),(40,44),(66,72)], 6)
assert p.model(p.tokens)['logits'].shape == (3, 4104)
try:
    ids, bias = MultiHeadAttention.plan(p)
except NotImplementedError:
    print("Forward OK, compiler missing")
else:
    assert ids.shape == (6,) and ids.dtype == torch.long
    assert bias.shape == (2, 3, 6) and bias.dtype == torch.float64
    print("Interface OK")
