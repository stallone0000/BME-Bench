import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


ACTION_2_VIDEO_IDX = {0: [], 1: [0], 2: [1], 3: [2], 4: [3]}
LABELS_STR_2_INT = {'No AS': 0, 'Early AS': 1, 'Significant AS': 2}


class StudyReader(nn.Module):
    def __init__(self, *, n_videos=4, n_sims=40, n_classes=3, d_model=64, n_layers=6, n_heads=8, d_mlp=256, d_head=8,
                 pool='cls', dropout=0.1, emb_dropout=0.1, logger=None):
        super().__init__()

        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        self.n_videos = n_videos

        self.to_patch_embedding = nn.Sequential(
            nn.LayerNorm(n_sims),
            nn.Linear(n_sims, d_model),
            nn.LayerNorm(d_model),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, n_videos + 1, d_model))
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(d_model, n_layers, n_heads, d_head, d_mlp, dropout)
        self.pool = pool

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, n_classes)
        )

    def forward(self, studies, mask_idx=None):
        """
        studies: (B, N_videos, N_similarities)
        mask_idx: Optional[Tensor] of shape (B, N_videos),
                    where 1 => video is masked out, 0 => video is not masked out.
                    If None, no masking is applied.
        """
        x = self.to_patch_embedding(studies)
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=b)
        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding
        x = self.dropout(x)

        attn_mask_2d = self.attention_mask(mask_idx)

        x, attn = self.transformer(x, attn_mask=attn_mask_2d)
        x = x.mean(dim=1) if self.pool == 'mean' else x[:, 0]
        pred_label = self.mlp_head(x)

        return pred_label, attn

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, attn_mask=None, **kwargs):
        return self.fn(self.norm(x), attn_mask=attn_mask, **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, attn_mask=None):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, d_model, n_heads, d_head, dropout=0.):
        super().__init__()
        inner_dim = d_head * n_heads
        project_out = not (n_heads == 1 and d_head == d_model)

        self.n_heads = n_heads
        self.scale = d_head ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(d_model, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, d_model),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x, attn_mask=None):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.n_heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        if attn_mask is not None:
            # attn_mask shape is expected to be (B, 1, N, N) or broadcastable to (B, h, N, N)
            dots = dots.masked_fill(attn_mask == 0, float('-inf'))

        attn = self.attend(dots)
        out = torch.matmul(self.dropout(attn), v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out), attn


class Transformer(nn.Module):
    def __init__(self, d_model, n_layers, n_heads, d_head, d_mlp, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(n_layers):
            self.layers.append(nn.ModuleList([
                PreNorm(d_model, Attention(d_model, n_heads, d_head, dropout=dropout)),
                PreNorm(d_model, FeedForward(d_model, d_mlp, dropout=dropout))
            ]))

    def forward(self, x, attn_mask=None):
        for attn, ff in self.layers:
            attn_out, attn_w = attn(x, attn_mask=attn_mask)
            x = attn_out + x
            x = ff(x) + x
        return x, attn_w




def load_reader(reader_type=StudyReader):
    import numpy as np
    from pathlib import Path
    model = reader_type()
    flat = np.load(Path(__file__).with_name("frozen.npy"), allow_pickle=False)
    offset = 0
    with torch.no_grad():
        for tensor in model.state_dict().values():
            end = offset + tensor.numel()
            tensor.copy_(torch.from_numpy(flat[offset:end]).reshape(tensor.shape))
            offset = end
    assert offset == flat.size
    return model.eval().requires_grad_(False)
