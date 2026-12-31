import torch
from torch import nn
from .diffusion_model import Wavenet
from .util import calc_diffusion_step_embedding
from einops.layers.torch import Rearrange
from einops import rearrange
import numpy as np
from math import sqrt
from functools import partial
INIT_STD = 0.02
param_init_fn = torch.rand

class LatentActivityExtractor(nn.Module):

    def __init__(self, model: Wavenet, start=0, end=None, diffusion_t=1, query=['inter'], use_cond=None):
        super().__init__()
        self.model = model
        for p in self.model.parameters():
            p.detach_()
        self.start = start
        self.end = end or len(model.layers)
        assert self.start < self.end and self.end <= len(model.layers)
        self.n_layer = self.end - self.start
        self.init_rearr = Rearrange('B C ... -> (B C) ...')
        self.query = query
        for q in query:
            assert q in ('inter', 'gate', 'filter')
        if use_cond is not None:
            self.cond = nn.Buffer(torch.tensor(use_cond, dtype=torch.long).reshape(-1, 1))
            self.C = self.cond.shape[0]
        else:
            self.C = model.n_class
            if model.have_null_class:
                self.C -= 1
            self.cond = nn.Buffer(torch.arange(self.C, dtype=torch.long).unsqueeze(-1))
        self.diffusion_steps = nn.Buffer(torch.full((self.C, 1), diffusion_t, dtype=torch.long))

    @torch.no_grad()
    def forward(self, input, is_caching=None, rate=1):
        query, start, end = self.query, self.start, self.end
        x = input[0]
        local_cond = input[1] if len(input) > 1 else None
        B = x.shape[0]
        x = self.init_rearr(x)
        if x.dim() < 3:
            x = x.unsqueeze(1)
        fold = 1
        if x.shape[2] > 1000:
            assert rate == 1
            fold = x.shape[2] // 1000
        x = rearrange(x, 'B C (f L) -> (B f) C L', f=fold)
        if local_cond is not None:
            local_cond = self.init_rearr(local_cond)
            if local_cond.dim() < 4:
                local_cond = local_cond.unsqueeze(1)
            local_cond = rearrange(local_cond, 'B ... (f L) -> (B f) ... L', f=fold)
        diffusion_steps = self.diffusion_steps.repeat(B * fold, 1)
        cond = self.cond.repeat(B * fold, 1)
        cond = self.model.calc_cond(diffusion_steps, cond)
        x = rearrange(x, 'B H L -> B L H')
        x = self.model.in_layer(x)
        latent_activities = []
        for i, l in enumerate(self.model.layers):
            if i == end:
                break
            x, _, query_result = l(x, cond, local_cond, query=query, skip_skip=True, rate=rate)
            if i >= start:
                tokens = torch.stack(query_result, dim=1)
                latent_activities.append(tokens)
        latent_activities = torch.stack(latent_activities, dim=1)
        latent_activities = rearrange(latent_activities, '(B C) ... -> B C ...', C=self.C)
        latent_activities = rearrange(latent_activities, '(B f) C n q L H -> B C n q (f L) H', f=fold)
        return latent_activities

class LatentActivityReducer(nn.Module):

    def __init__(self, query=['inter'], reduce=['mean'], rescale=False, L=1000, window_size=200, window_step=200, pool_merge='share', multi_query_merge='seq'):
        super().__init__()
        n_q = len(query)
        assert n_q == len(reduce)
        self.reduce = []
        self.rescale = []
        for r, q in zip(reduce, query):
            match q:
                case 'gate':
                    w = 2
                    b = -1
                case _:
                    w = 1
                    b = 0
            match r:
                case 'mean':
                    self.reduce.append(torch.mean)
                case 'std':
                    self.reduce.append(torch.std)
                    w *= 2
                    b = -1
                case _:
                    raise NotImplementedError(r)
            if rescale:
                self.rescale.append(lambda x: x * w + b)
            else:
                self.rescale.append(lambda x: x)
        d_kv_embed_factor = 1
        assert (L - window_size) % window_step == 0
        self.L = L
        self.window_size = window_size
        self.window_step = window_step
        n_pool = (L - window_size) // window_step + 1
        self.n_pool = n_pool
        self.pre_pool_rearr = Rearrange('B C n q (p l) H -> B C n q p H l', p=n_pool)
        match pool_merge:
            case 'mix':
                self.pool_merge = Rearrange('B C n q p H -> B n 1 q (p C) H')
            case 'cat':
                d_kv_embed_factor *= n_pool
                self.pool_merge = Rearrange('B C n q p H -> B n 1 q C (p H)')
            case 'share':
                self.pool_merge = Rearrange('B C n q p H -> B n p q C H')
            case _:
                raise NotImplementedError()
        self.n_query = n_q
        if n_q > 1:
            match multi_query_merge:
                case 'cat':
                    d_kv_embed_factor *= n_q
                    self.multi_query_merge = Rearrange('B n P q C H -> B n 1 P 1 C (q H)')
                case 'seq':
                    self.multi_query_merge = Rearrange('B n P q C H -> B n 1 P q C H')
                case 'ind':
                    self.multi_query_merge = Rearrange('B n P q C H -> B n q P 1 C H')
                case _:
                    raise NotImplementedError()
        else:
            self.multi_query_merge = Rearrange('B n P 1 C H -> B n 1 P 1 C H')
            self.multi_query_unpack = lambda x: x
            self.multi_query_repack = lambda x: x
        self.d_kv_embed_factor = d_kv_embed_factor

    @torch.no_grad()
    def forward(self, input, rate=1):
        if rate != 1:
            assert (_l := (self.L * rate)).is_integer() and input.shape[4] == _l
        all_tokens = input.unfold(dimension=4, size=self.window_size, step=self.window_step)
        all_tokens = all_tokens.unbind(dim=3)
        temp = []
        for at, r, rs in zip(all_tokens, self.reduce, self.rescale):
            at = rs(r(at, dim=-1))
            temp.append(at)
        all_tokens = torch.stack(temp, dim=3)
        all_tokens = self.pool_merge(all_tokens)
        all_tokens = self.multi_query_merge(all_tokens)
        return all_tokens

    # Downstream extension
    def fuse(self, tokens, maps, prototype):
        """Return a representation for the temporal decoder."""
        raise NotImplementedError
