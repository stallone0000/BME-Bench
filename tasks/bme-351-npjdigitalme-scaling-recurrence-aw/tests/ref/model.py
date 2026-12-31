"""Small visit decoder, fixed-width event sets and isolated future queries."""
import math
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from dataset import UnifiedSeqEHRDataset


def rotate_half(x):
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return x.flatten(-2)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, use_xpos=False):
        super().__init__()
        self.register_buffer("freqs", 1. / (10000 ** (torch.arange(0, dim, 2).float() / dim)))

    def rotate_queries_or_keys(self, t, days):
        freqs = (days[:, None, :, None] * self.freqs).repeat_interleave(2, dim=-1)
        return t * freqs.cos() + rotate_half(t) * freqs.sin()


class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.rotary = config.rotary
        self.use_xpos  = config.use_xpos
        if self.rotary:
            self.rotary_emb = RotaryEmbedding(dim = config.n_embd // self.n_head, use_xpos = config.use_xpos)

    def forward(self, x, batch_bias, days = None):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        batch_bias = batch_bias.unsqueeze(1)

        if self.rotary:
            q = self.rotary_emb.rotate_queries_or_keys(q, days)
            k = self.rotary_emb.rotate_queries_or_keys(k, days)
        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=batch_bias, dropout_p=self.dropout if self.training else 0, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x, batch_bias, days = None):
        x = x + self.attn(self.ln_1(x),batch_bias=batch_bias, days = days)
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    block_size: int = 128
    vocab_size: int = 14
    n_layer: int = 2
    n_head: int = 2
    n_embd: int = 16
    dropout: float = 0.0
    bias: bool = True
    rotary: bool = True
    use_xpos: bool = False


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, days, target_mask, pad_mask, batch_bias):
        tok_emb = self.transformer.wte(idx)
        x = self.transformer.drop(tok_emb * pad_mask.unsqueeze(-1))
        for block in self.transformer.h:
            x = block(x, batch_bias, days)
        x = self.transformer.ln_f(x)
        head_input = x[target_mask.bool()]
        logits = self.lm_head(head_input)
        return logits.to(torch.float32)

    def scenarios(self, panel, evidence):
        """Return (first, mass) for the fixed history budget."""
        raise NotImplementedError


def aggregate_logits(logits_masked, mask, method="sum", dim=1):
    """
    Aggregate logits using different methods

    Args:
        logits_masked: tensor of logits
        mask: boolean tensor indicating which classes to aggregate
        method: aggregation method to use
        dim: dimension to aggregate over (1 for processing, 2 for eval)

    Returns:
        aggregated logits tensor
    """
    if method == "sum":
        # Simple sum of logits
        return torch.sigmoid(logits_masked[..., mask].sum(dim=dim))


def load_decoder():
    from pathlib import Path
    model = GPT(GPTConfig())
    state = np.loadtxt(Path(__file__).with_name('params.txt'), dtype=np.float32)
    torch.nn.utils.vector_to_parameters(torch.from_numpy(state), model.parameters())
    return model.eval().requires_grad_(False)


def visit_batch(tier, days, active, horizons, extra=None):
    """days includes the disease-free baseline. All queries are independent."""
    n, v = days.shape
    h = len(horizons)
    ids = np.empty((n, v, 5 if extra is None else 8), dtype=np.int64)
    ids[:, :, 0] = tier[:, None] + 2
    ids[:, :, 1:4] = active * np.arange(5, 8)
    if extra is not None:
        ids[:, :, 4:7] = extra
    ids[:, :, -1] = 1
    tokens = np.pad(ids.reshape(n, -1)[:, :-1], ((0, 0), (0, h)), constant_values=1)
    pos = np.repeat(days, ids.shape[2], axis=1)
    pos[:, ids.shape[2]-1:-1:ids.shape[2]] = days[:, 1:]
    att = pos.copy()
    att[:, ids.shape[2]-1:-1:ids.shape[2]] -= 1
    pos = np.concatenate([pos[:, :-1], days[:, -1:] + np.array(horizons)], axis=1)
    att = np.concatenate([att[:, :-1], days[:, -1:] + np.array(horizons)], axis=1)
    mask = UnifiedSeqEHRDataset()._create_attention_matrix(att.T).transpose(2, 0, 1)
    valid = tokens != 0
    mask &= valid[:, None, :]
    mask[:, -h:, -h:] = np.eye(h, dtype=bool)
    predict = tokens == 1
    if extra is None:
        predict[:, :-h] = False
    return tuple(map(torch.from_numpy, (tokens, pos.astype('f'), predict, valid, mask)))


@torch.no_grad()
def forecast(net, panel, first):
    n, s, _ = first.shape
    t = panel['day'].shape[1]
    out = []
    for start in range(0, n * s, 256):
        ix = np.arange(start, min(n*s, start+256))
        rows = ix // s
        active = np.arange(t+1)[None, :, None] >= first.reshape(-1, 3)[ix, None, :]
        days = np.pad(panel['day'][rows], ((0, 0), (1, 0)))
        logits = net(*visit_batch(panel['tier'][rows], days, active, [730, 1825]))
        pooled = aggregate_logits(logits[:, 8:].reshape(-1, 2), [0, 1])
        out.append(pooled.reshape(-1, 2, 3).numpy())
    return np.concatenate(out).reshape(n, s, 2, 3)
