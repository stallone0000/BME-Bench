"""One tiny interface check with arbitrary signals and shapes."""
import torch
from EmbeddingsReduction import EmbeddingsReduction

torch.set_num_threads(2)
torch.manual_seed(8)
with torch.no_grad():
    cine = torch.diag_embed(8*(20+torch.rand(6,13,8)))
    y = EmbeddingsReduction()(torch.randn(8,5,160,12),
                              torch.full((8,5),200,dtype=torch.int64), cine)
    assert y.shape == (2,13,8) and torch.isfinite(y).all()
    print("interface OK")
