import numpy as np
import torch
from torch import nn
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.norm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x, mask=None):
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        if mask is not None:
            dots_mask = rearrange(mask, 'b i -> b 1 i 1') * rearrange(mask, 'b j -> b 1 1 j')
            mask_value = -torch.finfo(dots.dtype).max
            dots = dots.masked_fill(dots_mask, mask_value)

        attn = self.attend(dots)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                FeedForward(dim, mlp_dim, dropout=dropout)
            ]))

    def forward(self, x, mask=None, return_intermediate=False):
        intermediates = []
        for attn, ff in self.layers:
            x = attn(x, mask=mask) + x
            x = ff(x) + x
            if return_intermediate:
                intermediates.append(x)
        if return_intermediate:
            return self.norm(x), intermediates
        return self.norm(x)


class Encoder(nn.Module):
    def __init__(self, *, signal_size, patch_size, text_len, num_classes, dim, depth, heads, mlp_dim, pool='cls',
                 channels=1, dim_head=64, dropout=0., emb_dropout=0., vocab_size=30522, output='dense'):
        super().__init__()
        signal_len = signal_size  # this is temporal length
        patch_size = patch_size  # this is patch size

        assert signal_len % patch_size == 0, 'Dimensions must be divisible by the patch size.'

        num_patches = signal_len // patch_size  # this is the num of patches of which channel
        patch_dim = patch_size  # this is the dimension of patches

        self.num_patches = num_patches
        self.num_text = text_len
        self.num_channels = channels
        self.encoder_dim = dim
        self.vocab_size = vocab_size

        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        self.ts_to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) -> b c h p1', p1=patch_size),
            nn.Identity(),
            nn.Linear(patch_dim, dim),
            nn.Identity(),
        )  # time series projection embeddings

        self.text_to_embedding = nn.Sequential(
            nn.Embedding(vocab_size, dim),
            nn.LayerNorm(dim),
        )  # text projection embeddings

        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))

        self.ts_channel_type_embedding = nn.Parameter(torch.randn(1, channels, dim))
        self.text_type_embedding = nn.Parameter(torch.randn(1, 1, dim))

        ## time series and text embeddings
        self.ts_pos_embedding = nn.Parameter(torch.randn(1, num_patches, dim))
        self.text_pos_embedding = nn.Parameter(torch.randn(1, text_len, dim))

        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)


    def forward(self, ts, channel, text=None, mask=None, task='cls'):
        """
        seq: [batch_size, channel, ts]
        channel: [channel_indices]
        text: [batch_size, text_len]
        mask: [batch_size, num_tokens]
        """

        ### Step 1 Process time series ###
        ts = self.ts_to_patch_embedding(ts)
        b, c, n, _ = ts.shape
        num_ts_tokens = c*n

        ts_channel_emb = repeat(self.ts_channel_type_embedding[:, channel], '1 c d -> b c n d', n=n, b=b)
        ts += ts_channel_emb

        ts_position_emb = repeat(self.ts_pos_embedding, '1 n d -> b c n d', c=c, b=b)
        ts += ts_position_emb

        ts = rearrange(ts, 'b c n d -> b (c n) d')

        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=b)

        ### Step 2 Process text ###
        if text is not None:
            text = self.text_to_embedding(text)  # b x t x d
            text += self.text_pos_embedding
            text += self.text_type_embedding

            x = torch.cat((cls_tokens, ts, text), dim=1)

        else:
            x = torch.cat((cls_tokens, ts), dim=1)

        x = self.dropout(x)

        ### Step 3 Transformer ###
        x = self.transformer(x, mask=mask)
        return x[:, 1:].reshape(b, c, n, -1)

class ChannelWiseLinear(nn.Module):
    def __init__(self, num_channels, in_features, out_features):
        super(ChannelWiseLinear, self).__init__()
        self.num_channels = num_channels
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(num_channels, in_features, out_features))
        self.bias = nn.Parameter(torch.Tensor(num_channels, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        nn.init.zeros_(self.bias)

    def forward(self, x, channel_indices):
        # x: [total_patches, in_features]
        # channel_indices: [total_patches]
        weight = self.weight[channel_indices]  # [total_patches, in_features, out_features]
        bias = self.bias[channel_indices]      # [total_patches, out_features]
        x = torch.bmm(x.unsqueeze(1), weight).squeeze(1) + bias
        return x


class Receiver(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder(signal_size=200, patch_size=25, text_len=0, num_classes=1,
                               dim=48, depth=2, heads=3, dim_head=16, mlp_dim=96,
                               channels=13, vocab_size=1)
        self.readout = ChannelWiseLinear(13, 48, 25)

    def forward(self, x, ids, lost):
        b, c, n = lost.shape
        mask = torch.cat((lost.new_zeros((b, 1)), lost.flatten(1)), dim=1)
        z = self.encoder(x, ids, mask=mask)
        keys = ids[None, :, None].expand(b, c, n).reshape(-1)
        delta = self.readout(z.reshape(-1, 48), keys).view(b, c, n*25)
        return delta
