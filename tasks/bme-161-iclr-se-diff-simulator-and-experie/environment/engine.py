"""One deterministic training probe. All model inputs and outputs live on CPU."""
from types import SimpleNamespace
import torch
from vae.vae_model import MiniDecoderMSE


def instrument():
    torch.manual_seed(4149)
    decoder = MiniDecoderMSE(target_len=300, base=32).double().eval()
    decoder.requires_grad_(False)
    schedule = torch.linspace(.00085,.012,1000,dtype=torch.float64)
    return decoder, SimpleNamespace(alphas_cumprod=(1-schedule).cumprod(0))


def probe(seed):
    gen = torch.Generator().manual_seed(seed)
    xt, eps = torch.randn(2,4,4,128,dtype=torch.float64,generator=gen)
    t = torch.randint(0,850,(4,),generator=gen)
    return xt, eps.requires_grad_(), t
