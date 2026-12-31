# Modified excerpt under Apache-2.0. Standalone imports and compact documentation.
import torch
import torch.nn as nn
import torch.nn.functional as F


class SliceFeatureFusion(nn.Module):

    def __init__(
        self,
        slice_feat_dim: int = 512,
        fused_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
        reduce: bool = False,
    ):
        super().__init__()
        self.slice_feat_dim = slice_feat_dim
        self.num_heads = num_heads
        if not slice_feat_dim % num_heads == 0:
            raise ValueError("slice_feat_dim must be divisible by num_heads")
        self.qkv_proj = nn.Linear(slice_feat_dim, slice_feat_dim * 3)
        self.out_proj = nn.Sequential(nn.Linear(slice_feat_dim, fused_dim), nn.GELU())
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(self.slice_feat_dim)
        self.scale = (slice_feat_dim // num_heads) ** -0.5
        self.reduce = reduce

    def forward(self, slice_feats: torch.Tensor) -> torch.Tensor:
        B, N, C = slice_feats.shape
        qkv = self.qkv_proj(slice_feats)
        qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.dropout(attn_probs)
        attn_output = torch.matmul(attn_probs, v)
        attn_output = attn_output.transpose(1, 2).reshape(B, N, C)
        x = slice_feats + attn_output
        x = self.layer_norm(x)
        if self.reduce:
            x = x.mean(dim=1)
        fused = self.out_proj(x)
        return fused


class BiDirectionalCrossModalAttentionFusionV2(nn.Module):

    def __init__(
        self,
        image_emb_dim: int,
        metadata_emb_dim: int,
        embed_dim: int = 128,
        output_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
        ff_hidden_mult: int = 4,
    ):
        super().__init__()
        self.img_proj = nn.Linear(image_emb_dim, embed_dim)
        self.meta_proj = nn.Linear(metadata_emb_dim, embed_dim)
        self.img_to_meta_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.meta_to_img_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_img1 = nn.LayerNorm(embed_dim)
        self.norm_img2 = nn.LayerNorm(embed_dim)
        self.norm_meta1 = nn.LayerNorm(embed_dim)
        self.norm_meta2 = nn.LayerNorm(embed_dim)
        self.ff_img = nn.Sequential(
            nn.Linear(embed_dim, ff_hidden_mult * embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden_mult * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )
        self.ff_meta = nn.Sequential(
            nn.Linear(embed_dim, ff_hidden_mult * embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden_mult * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )
        self.output_proj = nn.Sequential(
            nn.Linear(2 * embed_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
        )
        self.weighted_pooling = nn.Linear(embed_dim, 1)

    def forward(self, img_feat: torch.Tensor, meta_feat: torch.Tensor):
        img_emb_seq = self.img_proj(img_feat)
        meta_emb_seq = self.meta_proj(meta_feat)
        img_attn_out, _ = self.img_to_meta_attn(
            query=img_emb_seq, key=meta_emb_seq, value=meta_emb_seq
        )
        img_out = self.norm_img1(img_attn_out + img_emb_seq)
        img_out_ff = self.ff_img(img_out)
        img_out = self.norm_img2(img_out + img_out_ff)
        meta_attn_out, _ = self.meta_to_img_attn(
            query=meta_emb_seq, key=img_emb_seq, value=img_emb_seq
        )
        meta_out = self.norm_meta1(meta_attn_out + meta_emb_seq)
        meta_out_ff = self.ff_meta(meta_out)
        meta_out = self.norm_meta2(meta_out + meta_out_ff)
        fused = torch.cat([img_out, meta_out], dim=-1)
        output = self.output_proj(fused)
        weights = F.softmax(self.weighted_pooling(output), dim=1)
        output = (output * weights).sum(dim=1)
        return output

    # Extension boundary
    def assemble(self, pixels, tags, frame_logits, trust, context):
        """Return phase-by-candidate marginals at each station."""
        raise NotImplementedError
