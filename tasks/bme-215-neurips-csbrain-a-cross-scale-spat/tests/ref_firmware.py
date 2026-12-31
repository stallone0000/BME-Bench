"""Independent reference firmware for BME-Bench hidden verification.

Self-contained copy of the unmodified reference encoder architecture and
seed-1309 calibration, plus the exact contract-compliant forward pass.
Never imports /workspace/recorder.py or /opt/factory.py so candidate edits
cannot tamper with ground-truth weights or forward semantics.
"""
from collections import defaultdict
import copy
from typing import Callable, Optional, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn import functional as Fun


LABELS = "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 Fz Cz Pz".split()
REGIONS = [0, 0, 0, 0, 4, 4, 1, 1, 3, 3, 0, 0, 2, 2, 2, 2, 0, 4, 1]
ORDER = [0, 10, 2, 16, 3, 11, 1, 6, 18, 7, 12, 14, 15, 13, 8, 9, 4, 17, 5]
INV_ORDER = [0] * len(ORDER)
for _i, _c in enumerate(ORDER):
    INV_ORDER[_c] = _i

BIPOLAR_CHAINS = [
    ["Fp1", "F7", "T3", "T5", "O1"],
    ["Fp2", "F8", "T4", "T6", "O2"],
    ["Fp1", "F3", "C3", "P3", "O1"],
    ["Fp2", "F4", "C4", "P4", "O2"],
    ["Fz", "Cz", "Pz"],
]
BIPOLAR_EDGES = [
    (LABELS.index(a), LABELS.index(b))
    for chain in BIPOLAR_CHAINS
    for a, b in zip(chain[:-1], chain[1:])
]


class _RefRegionMaskBuilder:
    def __init__(self, num_channels: int, area_config: dict, device=None):
        self.num_channels = num_channels
        self.area_config = area_config
        self.device = device
        self.region_indices_dict = self._process_region_indices()
        self.attention_mask = self._build_attention_mask()

    def _process_region_indices(self):
        out = {}
        for region_name, region_info in self.area_config.items():
            sl = region_info["slice"]
            if isinstance(sl, slice):
                out[region_name] = list(range(sl.start or 0, sl.stop, sl.step or 1))
            else:
                out[region_name] = list(sl)
        return out

    def _build_attention_mask(self):
        device = self.device if self.device is not None else torch.device("cpu")
        mask = torch.ones(self.num_channels, self.num_channels, device=device) * float("-inf")
        num_groups = max(len(idx) for idx in self.region_indices_dict.values())
        groups = [[] for _ in range(num_groups)]
        for g in range(num_groups):
            for _, region_indices in self.region_indices_dict.items():
                n_e = len(region_indices)
                if n_e == 0:
                    continue
                groups[g].append(region_indices[g % n_e])
        for group_electrodes in groups:
            for i1 in group_electrodes:
                for i2 in group_electrodes:
                    mask[i1, i2] = 0.0
        return mask

    def get_mask(self):
        return self.attention_mask

    def get_region_indices(self):
        return self.region_indices_dict


class _RefEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
        layer_norm_eps: float = 1e-5,
        batch_first: bool = False,
        bias: bool = True,
        area_config: dict = {},
        sorted_indices: list = [],
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.batch_first = batch_first
        self.inter_region_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, bias=bias, batch_first=batch_first
        )
        self.inter_window_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, bias=bias, batch_first=batch_first
        )
        self.global_fc = nn.Linear(d_model, d_model, bias=bias)
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=bias)
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        if isinstance(activation, str):
            activation = getattr(F, activation, F.relu)
        self.activation = activation
        self.area_config = area_config
        self.mask_builder = None
        self.region_attn_mask = None
        self.region_indices_dict = None
        if area_config is not None:
            total_channels = sum(
                len(range(info["slice"].start or 0, info["slice"].stop, info["slice"].step or 1))
                if isinstance(info["slice"], slice)
                else len(info["slice"])
                for info in area_config.values()
            )
            self.mask_builder = _RefRegionMaskBuilder(total_channels, area_config)
            self.region_attn_mask = self.mask_builder.get_mask()
            self.region_indices_dict = self.mask_builder.get_region_indices()

    def forward(self, src: Tensor, area_config: Optional[dict] = None) -> Tensor:
        x = src
        x = x + self._inter_window_attention_exact(self.norm1(x))
        x = x + self._inter_region_attention_static(self.norm2(x))
        x = x + self._ff_block(self.norm3(x))
        return x

    def _inter_window_attention_exact(self, x: Tensor) -> Tensor:
        # Exact mod-5 temporal grouping starting at patch 0; short last group has zero artificial keys/values.
        batch, chans, T, fea = x.shape
        out = torch.empty_like(x)
        for r in range(min(T, 5)):
            idx = list(range(r, T, 5))
            sub = x[:, :, idx, :].reshape(batch * chans, len(idx), fea)
            y = self.inter_window_attn(sub, sub, sub, need_weights=False)[0]
            out[:, :, idx, :] = y.reshape(batch, chans, len(idx), fea)
        return self.dropout2(out)

    def _inter_region_attention_static(self, x: Tensor) -> Tensor:
        batch, chans, T, fea = x.shape
        x_flat = x.permute(0, 2, 1, 3).reshape(batch * T, chans, fea)
        global_features = torch.zeros_like(x_flat)
        for _, region_indices in self.region_indices_dict.items():
            region_global = x[:, region_indices, :, :].mean(dim=1, keepdim=True)
            region_global = region_global.permute(0, 2, 1, 3).reshape(batch * T, 1, fea)
            for idx in region_indices:
                global_features[:, idx : idx + 1, :] = region_global
        x_enhanced = x_flat + self.global_fc(global_features)
        attn_output = self.inter_region_attn(
            x_enhanced,
            x_enhanced,
            x_enhanced,
            attn_mask=self.region_attn_mask.to(x.device),
            need_weights=False,
        )[0]
        attn_output = attn_output.reshape(batch, T, chans, fea).permute(0, 2, 1, 3)
        return self.dropout1(attn_output)

    def _ff_block(self, x: Tensor) -> Tensor:
        B, C, T, fea = x.shape
        x_flat = x.permute(0, 2, 1, 3).reshape(B * T, C, fea)
        x_ff = self.linear2(self.dropout(self.activation(self.linear1(x_flat))))
        return self.dropout3(x_ff.reshape(B, T, C, fea).permute(0, 2, 1, 3))


class _RefEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = None


class _RefTemEmbedEEGLayer(nn.Module):
    def __init__(self, dim_in, dim_out, kernel_sizes, stride=1):
        super().__init__()
        kernel_sizes = sorted(kernel_sizes)
        num_scales = len(kernel_sizes)
        dim_scales = [int(dim_out / (2 ** i)) for i in range(1, num_scales)]
        dim_scales = [*dim_scales, dim_out - sum(dim_scales)]
        self.convs = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels=dim_in,
                    out_channels=dim_scale,
                    kernel_size=(kt, 1),
                    stride=(stride, 1),
                    padding=((kt - 1) // 2, 0),
                )
                for (kt,), dim_scale in zip(kernel_sizes, dim_scales)
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        # Operate on patch axis independently per electrode, mixing feature axis as input planes.
        batch, chans, time, d_model = x.shape
        x_c = x.permute(0, 1, 3, 2).contiguous().view(batch * chans, d_model, time, 1)
        fmaps = [conv(x_c) for conv in self.convs]
        cat = torch.cat(fmaps, dim=1)
        return cat.squeeze(-1).view(batch, chans, -1, time).permute(0, 1, 3, 2).contiguous()


class _RefBrainEmbedEEGLayer(nn.Module):
    def __init__(self, dim_in=200, dim_out=200, total_regions=5):
        super().__init__()
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.total_regions = total_regions
        kernel_sizes = [1, 3, 5]
        dim_scales = [dim_out // (2 ** (i + 1)) for i in range(len(kernel_sizes) - 1)]
        dim_scales.append(dim_out - sum(dim_scales))
        self.region_blocks = nn.ModuleDict(
            {
                f"region_{i}": nn.ModuleList(
                    [
                        nn.Conv2d(
                            in_channels=dim_in,
                            out_channels=dim_scale,
                            kernel_size=(k, 1),
                            padding=(0, 0),
                            groups=1,
                        )
                        for k, dim_scale in zip(kernel_sizes, dim_scales)
                    ]
                )
                for i in range(total_regions)
            }
        )

    def forward(self, x: Tensor, area_config: dict) -> Tensor:
        batch, chans, T, fea = x.shape
        output = torch.zeros((batch, chans, T, self.dim_out), device=x.device, dtype=x.dtype)
        for region_key, region_info in area_config.items():
            if region_key not in self.region_blocks:
                continue
            channel_slice = region_info["slice"]
            n_electrodes = region_info["channels"]
            x_region = x[:, channel_slice, :, :]
            x_trans = x_region.permute(0, 2, 1, 3).reshape(-1, n_electrodes, fea)
            x_trans = x_trans.permute(0, 2, 1).unsqueeze(-1)
            fmap_outputs = []
            for conv, k in zip(self.region_blocks[region_key], [1, 3, 5]):
                pad_size = (k - 1) // 2
                if n_electrodes == 1:
                    x_padded = Fun.pad(x_trans, (0, 0, pad_size, pad_size), mode="constant", value=0)
                else:
                    x_padded = Fun.pad(x_trans, (0, 0, pad_size, pad_size), mode="circular")
                fmap_outputs.append(conv(x_padded))
            fmap_cat = torch.cat(fmap_outputs, dim=1)
            fmap_out = fmap_cat.squeeze(-1).permute(0, 2, 1).reshape(batch, T, n_electrodes, self.dim_out)
            output[:, channel_slice, :, :] = fmap_out.permute(0, 2, 1, 3)
        return output


class _RefPatchEmbedding(nn.Module):
    def __init__(self, in_dim, out_dim, d_model, seq_len):
        super().__init__()
        self.d_model = d_model
        self.positional_encoding = nn.Sequential(
            nn.Conv2d(
                in_channels=d_model,
                out_channels=d_model,
                kernel_size=(19, 7),
                stride=(1, 1),
                padding=(9, 3),
                groups=d_model,
            ),
        )
        self.mask_encoding = nn.Parameter(torch.zeros(in_dim), requires_grad=False)
        self.proj_in = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=25, kernel_size=(1, 49), stride=(1, 25), padding=(0, 24)),
            nn.GroupNorm(5, 25),
            nn.GELU(),
            nn.Conv2d(in_channels=25, out_channels=25, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            nn.GroupNorm(5, 25),
            nn.GELU(),
            nn.Conv2d(in_channels=25, out_channels=25, kernel_size=(1, 3), stride=(1, 1), padding=(0, 1)),
            nn.GroupNorm(5, 25),
            nn.GELU(),
        )
        self.spectral_proj = nn.Sequential(
            nn.Linear(d_model // 2 + 1, d_model),
            nn.Dropout(0.1),
        )

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        bz, ch_num, patch_num, patch_size = x.shape
        if mask is None:
            mask_x = x
        else:
            mask_x = torch.where(mask.unsqueeze(-1), self.mask_encoding, x)

        flat_in = mask_x.contiguous().view(bz, 1, ch_num * patch_num, patch_size)
        patch_emb = self.proj_in(flat_in)
        patch_emb = patch_emb.permute(0, 2, 1, 3).contiguous().view(bz, ch_num, patch_num, self.d_model)

        flat_spec = mask_x.contiguous().view(bz * ch_num * patch_num, patch_size)
        spectral = torch.abs(torch.fft.rfft(flat_spec, dim=-1, norm="forward"))
        spectral = spectral.contiguous().view(bz, ch_num, patch_num, patch_size // 2 + 1)
        patch_emb = patch_emb + self.spectral_proj(spectral)

        pos = self.positional_encoding(patch_emb.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return patch_emb + pos


def _ref_weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    if isinstance(m, nn.Conv1d):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)


def _generate_area_config(brain_regions):
    region_to_channels = defaultdict(list)
    for channel_idx, region in enumerate(brain_regions):
        region_to_channels[region].append(channel_idx)
    area_config = {}
    for region, channels in region_to_channels.items():
        area_config[f"region_{region}"] = {
            "channels": len(channels),
            "slice": slice(channels[0], channels[-1] + 1),
        }
    return area_config


class ReferenceRecorder(nn.Module):
    def __init__(
        self,
        in_dim=200,
        out_dim=200,
        d_model=200,
        dim_feedforward=800,
        seq_len=30,
        n_layer=2,
        nhead=8,
        TemEmbed_kernel_sizes=[(1,), (3,), (5,)],
        brain_regions=None,
        sorted_indices=None,
    ):
        super().__init__()
        if brain_regions is None:
            brain_regions = list(REGIONS)
        if sorted_indices is None:
            sorted_indices = list(ORDER)
        self.patch_embedding = _RefPatchEmbedding(in_dim, out_dim, d_model, seq_len)
        self.TemEmbed_kernel_sizes = TemEmbed_kernel_sizes
        self.TemEmbedEEGLayer = _RefTemEmbedEEGLayer(
            dim_in=in_dim, dim_out=out_dim, kernel_sizes=TemEmbed_kernel_sizes, stride=1
        )
        self.brain_regions = list(brain_regions)
        self.area_config = _generate_area_config(sorted(self.brain_regions))
        self.BrainEmbedEEGLayer = _RefBrainEmbedEEGLayer(dim_in=in_dim, dim_out=out_dim)
        self.sorted_indices = list(sorted_indices)
        encoder_layer = _RefEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            area_config=self.area_config,
            sorted_indices=self.sorted_indices,
            batch_first=True,
            activation=F.gelu,
        )
        self.encoder = _RefEncoder(encoder_layer, num_layers=n_layer)
        self.proj_out = nn.Sequential(nn.Linear(d_model, out_dim))
        self.apply(_ref_weights_init)
        self.requires_grad_(False)
        self.eval()

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        x_int = x[:, self.sorted_indices, :, :]
        mask_int = mask[:, self.sorted_indices, :] if mask is not None else None
        patch_emb = self.patch_embedding(x_int, mask_int)
        for layer_idx in range(self.encoder.num_layers):
            patch_emb = self.TemEmbedEEGLayer(patch_emb) + patch_emb
            patch_emb = self.BrainEmbedEEGLayer(patch_emb, self.area_config) + patch_emb
            patch_emb = self.encoder.layers[layer_idx](patch_emb, self.area_config)
        out_int = self.proj_out(patch_emb)
        return out_int[:, INV_ORDER, :, :]


def build_reference_firmware() -> ReferenceRecorder:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1309)
        return ReferenceRecorder(n_layer=2, brain_regions=REGIONS, sorted_indices=ORDER)
