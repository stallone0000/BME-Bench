#*----------------------------------------------------------------------------*
#* Copyright (C) 2025-2026 ETH Zurich, Switzerland                            *
#* SPDX-License-Identifier: Apache-2.0                                        *
#*                                                                            *
#* Licensed under the Apache License, Version 2.0 (the "License");            *
#* you may not use this file except in compliance with the License.           *
#* You may obtain a copy of the License at                                    *
#*                                                                            *
#* http://www.apache.org/licenses/LICENSE-2.0                                 *
#*                                                                            *
#* Unless required by applicable law or agreed to in writing, software        *
#* distributed under the License is distributed on an "AS IS" BASIS,          *
#* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.   *
#* See the License for the specific language governing permissions and        *
#* limitations under the License.                                             *
#*                                                                            *
#*----------------------------------------------------------------------------*

import math
from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Modified for CPU inference. Reduced configuration, torch-native reshapes
# and MLP, no stochastic depth or downstream training dependencies.

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features, act_layer, drop):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.act = act_layer()
        self.drop = nn.Dropout(drop)
    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))

__call_trunc_normal_ = nn.init.trunc_normal_
def trunc_normal_(tensor, mean=0.0, std=1.0):
    __call_trunc_normal_(tensor, mean=mean, std=std, a=-std, b=std)


@dataclass(eq=False)
class RotaryPositionalEmbeddings(nn.Module):
    """
    In this implementation we cache the embeddings for each position upto
    ``max_seq_len`` by computing this during init.

    Args:
        dim (int): Embedding dimension. This is usually set to the dim of each
            head in the attention module computed as ``embed_dim // num_heads``
        max_seq_len (int): Maximum expected sequence length for the
            model, if exceeded the cached freqs will be recomputed
        base (int): The base for the geometric progression used to compute
            the rotation angles
    """

    dim: int
    max_seq_len: int = 4096
    base: int = 10_000

    def __post_init__(self):
        super().__init__()
        self.rope_init()

    def rope_init(self):
        """Initialize the RoPE embeddings and cache."""
        # ensure dim is int
        dim = int(self.dim)
        theta = 1.0 / (
            self.base
            ** (torch.arange(0, dim, 2, dtype=torch.float32)[: dim // 2] / dim)
        )
        self.register_buffer("theta", theta, persistent=False)
        self.build_rope_cache(self.max_seq_len)

    def build_rope_cache(self, max_seq_len: int = 4096) -> None:
        """Build the RoPE cache for positions up to max_seq_len."""
        # Create position indexes `[0, 1, ..., max_seq_len - 1]`
        seq_idx = torch.arange(0, max_seq_len, dtype=torch.float32)  # type: ignore

        # Outer product of theta and position index; output tensor has
        # a shape of [max_seq_len, dim // 2]
        idx_theta = torch.einsum("i, j -> ij", seq_idx, self.theta).float()

        # cache includes both the cos and sin components and so the output shape is
        # [max_seq_len, dim // 2, 2]
        cache: torch.Tensor = torch.stack(
            [torch.cos(idx_theta), torch.sin(idx_theta)], dim=-1
        )
        self.register_buffer("cache", cache, persistent=False)

    def forward(
        self, x: torch.Tensor, *, input_pos: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): input tensor with shape
                ``[b, s, n_h, h_d]``
            input_pos (Optional[torch.Tensor]): Optional tensor which contains the position ids
                of each token. During training, this is used to indicate the positions
                of each token relative to its sample when packed, shape [b, s].
                During inference, this indicates the position of the current token.
                If none, assume the index of the token is its position id. Default is None.

        Returns:
            torch.Tensor: output tensor with shape ``[b, s, n_h, h_d]``

        Notation used for tensor shapes:
            - b: batch size
            - s: sequence length
            - n_h: num heads
            - h_d: head dim
        """
        # input tensor has shape [b, s, n_h, h_d]
        seq_len = x.size(1)

        # extract the values based on whether input_pos is set or not
        if input_pos is None:
            rope_cache = self.cache[:seq_len]  # type: ignore
        else:
            input_pos = input_pos.to(torch.long)
            rope_cache = self.cache[input_pos]  # type: ignore

        # reshape input; the last dimension is used for computing the output.
        # Cast to float to match the reference implementation
        # tensor has shape [b, s, n_h, h_d // 2, 2]
        xshaped = x.float().reshape(*x.shape[:-1], -1, 2)

        # reshape the cache for broadcasting
        # tensor has shape [b, s, 1, h_d // 2, 2] if packed samples,
        # otherwise has shape [1, s, 1, h_d // 2, 2]
        rope_cache = rope_cache.reshape(-1, xshaped.size(1), 1, xshaped.size(3), 2)

        # tensor has shape [b, s, n_h, h_d // 2, 2]
        x_out = torch.stack(
            [
                xshaped[..., 0] * rope_cache[..., 0]
                - xshaped[..., 1] * rope_cache[..., 1],
                xshaped[..., 1] * rope_cache[..., 0]
                + xshaped[..., 0] * rope_cache[..., 1],
            ],
            -1,
        )

        # tensor has shape [b, s, n_h, h_d]
        x_out = x_out.flatten(3)
        return x_out.type_as(x)


@dataclass(eq=False)
class PatchEmbedWaveformKeepChans(nn.Module):
    """
    Patch embedding layer for waveform data that keeps channel information.

    This module embeds patches from waveform inputs while preserving the channel dimension.
    It uses a 2D convolution to project patches into an embedding space, and rearranges
    the output to flatten patches across channels and time.

    Args:
        img_size (int): The size of the input waveform in the time dimension.
        patch_size (int): The size of each patch in the time dimension.
        in_chans (int): Number of input channels.
        embed_dim (int): Dimensionality of the embedding space.
    """

    img_size: int
    patch_size: int
    in_chans: int
    embed_dim: int

    def __post_init__(self):
        super().__init__()
        self.num_patches = (self.img_size // self.patch_size) * self.in_chans
        self.proj = nn.Conv2d(
            1,
            self.embed_dim,
            kernel_size=(1, self.patch_size),
            stride=(1, self.patch_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input waveform tensor of shape (B, C, T)
        Returns:
            Patch embeddings of shape (B, N, D) where N is number of patches and D is embed_dim
        """
        # shared projection layer across channels
        x = self.proj(x.unsqueeze(1))
        x = x.flatten(2).transpose(1, 2)
        return x


@dataclass(eq=False)
class PatchingModule(nn.Module):
    """Image to Patch Embedding of choice according to the parameters given."""

    img_size: int
    patch_size: int
    in_chans: int
    embed_dim: int

    def __post_init__(self):
        super().__init__()
        self.patch_embed = PatchEmbedWaveformKeepChans(
            self.img_size, self.patch_size, self.in_chans, self.embed_dim
        )
        self.num_patches = self.patch_embed.num_patches
        self.init_patch_embed()

    def init_patch_embed(self):
        # initialize patch_embed like nn.Linear (instead of nn.Conv2d)
        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.patch_embed(x)


@dataclass(eq=False)
class RotarySelfAttentionBlock(nn.Module):
    """
    A self-attention block that incorporates rotary positional embeddings (RoPE) for enhanced positional awareness.

    This module implements multi-head self-attention with rotary positional embeddings applied to query and key tensors,
    followed by scaled dot-product attention. It is designed for transformer-based architectures, particularly in vision
    or sequence modeling tasks where positional information is crucial.

    Attributes:
        dim (int): The dimensionality of the input and output features.
        num_heads (int): The number of attention heads.
        rope (RotaryPositionalEmbeddings): The rotary positional embedding module.
        scale (float): The scaling factor for attention logits.
        qkv (nn.Linear): Linear layer for projecting input to query, key, and value.
        attn_drop_fn (nn.Dropout): Dropout layer for attention weights.
        proj (nn.Linear): Linear layer for projecting attention output.
        proj_drop (nn.Dropout): Dropout layer for projection output.
    """

    dim: int
    num_heads: int = 8
    qkv_bias: bool = False
    attn_drop: float = 0.0
    proj_drop: float = 0.0

    def __post_init__(self):
        super().__init__()
        head_dim = self.dim // self.num_heads
        self.rope = RotaryPositionalEmbeddings(
            dim=head_dim,
            max_seq_len=1024,
            base=10_000,
        )
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=self.qkv_bias)
        self.attn_drop_fn = nn.Dropout(self.attn_drop)
        self.proj = nn.Linear(self.dim, self.dim)
        self.p_drop = nn.Dropout(self.proj_drop)

    def forward(
        self,
        x: torch.Tensor,
        pos_ids: torch.Tensor = None,
        attn_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass for rotary self-attention block."""
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )  # (K, B, H, N, D)
        q, k, v = qkv.unbind(0)  # each: (B, H, N, D)

        # Transpose to [B, N, H, D] for RoPE
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)

        q = self.rope(q, input_pos=pos_ids)
        k = self.rope(k, input_pos=pos_ids)

        # Transpose back to [B, H, N, D] for SDPA
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)

        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,  # Mask out padded channels
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=False,
        )

        x = x.transpose(2, 1).reshape(B, N, C)
        x = self.proj(x)
        x = self.p_drop(x)
        return x


@dataclass(eq=False)
class RotaryTransformerBlock(nn.Module):
    """
    A transformer block that incorporates rotary self-attention for enhanced positional encoding.

    This block applies layer normalization, rotary self-attention, and a multi-layer perceptron (MLP)
    in sequence, with drop paths for regularization. It follows a standard transformer
    architecture but uses rotary embeddings to improve handling of sequential data.

    Args:
        dim (int): The dimensionality of the input and output features.
        num_heads (int): The number of attention heads in the self-attention mechanism.
        mlp_ratio (float, optional): The ratio of hidden features in the MLP to the input dimension. Defaults to 4.0.
        qkv_bias (bool, optional): Whether to include bias terms in the query, key, and value projections. Defaults to False.
        drop (float, optional): Dropout rate for the MLP and attention projections. Defaults to 0.0.
        attn_drop (float, optional): Dropout rate specifically for the attention weights. Defaults to 0.0.
        drop_path (float, optional): Drop path rate for stochastic depth regularization. Defaults to 0.0.
    """

    dim: int
    num_heads: int
    mlp_ratio: float = 4.0
    qkv_bias: bool = False
    drop: float = 0.0
    attn_drop: float = 0.0
    drop_path: float = 0.0
    norm_layer = nn.LayerNorm

    def __post_init__(self):
        super().__init__()
        self.norm1 = self.norm_layer(self.dim)
        self.attn = RotarySelfAttentionBlock(
            dim=self.dim,
            num_heads=self.num_heads,
            qkv_bias=self.qkv_bias,
            attn_drop=self.attn_drop,
            proj_drop=self.drop,
        )
        self.drop_path1 = (
            nn.Identity()
        )
        self.drop_path2 = (
            nn.Identity()
        )
        self.norm2 = self.norm_layer(self.dim)
        self.mlp = Mlp(
            in_features=self.dim,
            hidden_features=int(self.dim * self.mlp_ratio),
            act_layer=nn.GELU,
            drop=self.drop,
        )

    def forward(
        self,
        x: torch.Tensor,
        pos_ids: torch.Tensor = None,
        attn_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        x = x + self.drop_path1(
            self.attn(self.norm1(x), pos_ids=pos_ids, attn_mask=attn_mask)
        )
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


@dataclass(eq=False)
class PatchReconstructionHead(nn.Module):
    """
    A neural network module for reconstructing image patches from token embeddings.

    This head takes token embeddings as input and projects them back to the pixel space
    for patch reconstruction. It is designed for use in vision transformer models where
    patches are embedded and then reconstructed.

        img_size (int): The size of the input image.
        patch_size (int): The size of each patch.
        in_chans (int): Number of input channels.
        embed_dim (int): Dimensionality of the embedding space.

    Attributes:
        in_chans (int): Number of input channels.
        img_size (int): The size of the input image.
        patch_size (int): The size of each patch.
        embed_dim (int): Dimensionality of the embedding space.
        reconstruction_shape (int): Shape of the reconstructed patch, equal to patch_size.
        decoder_pred (nn.Linear): Linear layer for projecting embeddings to pixel space.
    """

    img_size: int
    patch_size: int
    in_chans: int
    embed_dim: int

    def __post_init__(self):
        super().__init__()
        self.reconstruction_shape = self.patch_size

        # Projection from embed space to pixel space
        self.decoder_pred = nn.Linear(self.embed_dim, self.reconstruction_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        No cls token is expected
        Args:
            x: [B, num_tokens, embed_dim] - token embeddings
        """
        x = self.decoder_pred(x)
        return x

@dataclass(eq=False)
class Receiver(nn.Module):

    img_size: int = 200
    patch_size: int = 20
    in_chans: int = 16
    embed_dim: int = 48
    n_layer: int = 2
    n_head: int = 3
    mlp_ratio: int = 2
    qkv_bias: bool = True
    attn_drop: float = 0.0
    proj_drop: float = 0.0
    drop_path: float = 0.0
    norm_layer = nn.LayerNorm

    def __post_init__(self):
        super().__init__()

        # The model has a fixed bank of channel embeddings for up to 16
        # channels. Runtime inputs may use fewer channels, but never more.
        assert 0 < self.in_chans <= 16, (
            f"in_chans must be between 1 and 16, got {self.in_chans}"
        )
        assert self.embed_dim % self.n_head == 0, (
            f"embed_dim ({self.embed_dim}) must be divisible by "
            f"n_head ({self.n_head})"
        )
        head_dim = self.embed_dim // self.n_head
        assert head_dim % 2 == 0, (
            f"Per-head dimension ({head_dim}) must be even for RoPE"
        )

        # Learnable mask token for pretraining (dimension: embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))

        # Learnable channel IDs (always initialized to the maximum number of channels, but only the first C are used based on input)
        self.channel_embed = nn.Parameter(torch.zeros(1, 16, 1, self.embed_dim))

        self.patch_embedding = PatchingModule(
            img_size=self.img_size,
            patch_size=self.patch_size,
            in_chans=self.in_chans,
            embed_dim=self.embed_dim,
        )
        self.num_patches = self.patch_embedding.num_patches

        self.blocks = nn.ModuleList(
            [
                RotaryTransformerBlock(
                    dim=self.embed_dim,
                    num_heads=self.n_head,
                    mlp_ratio=self.mlp_ratio,
                    qkv_bias=self.qkv_bias,
                    drop=self.proj_drop,
                    attn_drop=self.attn_drop,
                    drop_path=self.drop_path,
                )
                for _ in range(self.n_layer)
            ]
        )
        self.norm = self.norm_layer(self.embed_dim)


        self.model_head = PatchReconstructionHead(
            self.img_size, self.patch_size, self.in_chans, self.embed_dim)
        self.initialize_weights()

    def initialize_weights(self):
        """Initializes the model weights."""
        trunc_normal_(self.mask_token, std=0.02)
        trunc_normal_(self.channel_embed, std=0.02)

        self.apply(self._init_weights)
        self.fix_init_weight()

    def _init_weights(self, m):
        """Initializes the model weights."""
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def fix_init_weight(self):
        """Rescales the weights of attention and MLP layers to improve training stability."""

        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        for layer_id, layer in enumerate(self.blocks):
            rescale(layer.attn.proj.weight.data, layer_id + 1)
            rescale(layer.mlp.fc2.weight.data, layer_id + 1)

    def prepare_tokens(
        self, x_signal: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        _, C, T = x_signal.shape

        x_patched = self.patch_embedding(x_signal)  # [B, N, D] where N = C * P
        P = T // self.patch_size

        # Unflatten to grid:[Batch, Channels, Patches, Dim]
        x_patched = x_patched.reshape(-1, C, P, self.embed_dim)

        if mask is not None:
            # Reduce independent signal mask (B, C, T) to patch mask (B, C, P)
            mask_p = mask.reshape(-1, C, P, self.patch_size).any(
                dim=-1
            )
            mask_exp = mask_p.unsqueeze(-1)  # (B, C, P, 1)

            # Apply Masking
            x_patched = torch.where(
                mask_exp, self.mask_token.view(1, 1, 1, -1), x_patched
            )

        # Apply Spatial Identity
        # Crop to C channels, fewer channels can be used
        x = x_patched + self.channel_embed[:, :C, :, :]

        return x.flatten(1, 2)

    def forward(
        self,
        x_signal: torch.Tensor,
        mask: Optional[torch.BoolTensor] = None,
        pad_mask_ch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, C, T = x_signal.shape
        assert C <= 16, f"Input has {C} channels, but Receiver supports at most 16."
        assert T == self.img_size, (
            f"Input length ({T}) must match img_size ({self.img_size})"
        )
        x = self.prepare_tokens(x_signal, mask=mask)

        _, N, _ = x.shape
        # Number of patches per channel
        P = T // self.patch_size
        assert C * P == N, f"Token shape mismatch: expected {C * P} tokens, got {N}."

        # Cyclic Sequence for RoPE
        # Sequence resets for each channel:[0..P-1, 0..P-1, ...]
        pos_ids_single = torch.arange(P, device=x.device).repeat(C)
        pos_ids = pos_ids_single.unsqueeze(0).expand(B, -1)  # Shape (B, N)

        # Attention Masking for Padded Channels
        attn_mask = None
        if pad_mask_ch is not None:
            token_pad_mask = pad_mask_ch.repeat_interleave(P, dim=1)
            # Boolean mask for SDPA: True means keep, False means mask out
            attn_mask = (~token_pad_mask).reshape(B, 1, 1, N)

        # Pass through RoPE-Attention Blocks
        for blk in self.blocks:
            x = blk(x, pos_ids=pos_ids, attn_mask=attn_mask)

        # Final normalization
        x = self.norm(x)

        # Pass through task-specific head
        return self.model_head(x)

    def telemetry(self, electrode, case):
        """Differentiable companion stream, (16,200) -> (16,10,8)."""
        import torch
        mask = case['blank'].repeat_interleave(20, 1)
        patches = self(electrode.float()[None], mask[None], case['pad'][None])
        return (patches.view(16,10,20) @ case['bank'].float().T).masked_fill(
            case['pad'][:,None,None], 0.)

    # Receiver extension
    def recover(self, case):
        """Return estimated generator traces (200,7), torch.float64."""
        raise NotImplementedError
