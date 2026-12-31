# GPL-3.0, see COPYING. Adapted 2026-12-31 for fixed atlas inference.
import math
import torch
import torch.nn as nn

class GatedFusion(nn.Module):
    """
    Given two embeddings x_tmp and x_mss (same dimension),
    outputs a fused vector x_fused = g * x_tmp + (1-g) * x_mss
    where g is learned from a small MLP.
    """
    def __init__(self, embed_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x_tmp, x_mss):
        x_cat = torch.cat([x_tmp, x_mss], dim=-1)
        g = self.mlp(x_cat)
        x_fused = g * x_tmp + (1.0 - g) * x_mss
        return x_fused


class Adapter_Layer(nn.Module):
    def __init__(self,
                 in_channels,
                 bottleneck=32,
                 out_channels=None,
                 dropout=0.0,
                 init_option="lora",
                 adapter_scalar="1.0",
                 adapter_layernorm_option=None):
        super().__init__()
        self.in_channels = in_channels
        self.down_size = bottleneck
        self.out_channels = out_channels if out_channels is not None else in_channels

        self.adapter_layernorm_option = adapter_layernorm_option

        self.adapter_layer_norm = None
        if adapter_layernorm_option == "in" or adapter_layernorm_option == "out":
            self.adapter_layer_norm = nn.LayerNorm(self.in_channels)

        if adapter_scalar == "learnable_scalar":
            self.scale = nn.Parameter(torch.ones(1))
        else:
            self.scale = float(adapter_scalar)

        self.down_proj = nn.Linear(self.in_channels, self.down_size)
        self.non_linear_func = nn.ReLU()
        self.up_proj = nn.Linear(self.down_size, self.out_channels)

        self.dropout = dropout

        if init_option == "lora":
            with torch.no_grad():
                nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
                nn.init.zeros_(self.up_proj.weight)
                nn.init.zeros_(self.down_proj.bias)
                nn.init.zeros_(self.up_proj.bias)

    def forward(self, x, add_residual=True, residual=None):
        residual = x if residual is None else residual
        if self.adapter_layernorm_option == 'in':
            x = self.adapter_layer_norm(x)

        down = self.down_proj(x)
        down = self.non_linear_func(down)
        down = nn.functional.dropout(down, p=self.dropout, training=self.training)
        up = self.up_proj(down)

        up = up * self.scale

        if self.adapter_layernorm_option == 'out':
            up = self.adapter_layer_norm(up)

        if add_residual:
            output = up + residual
        else:
            output = up

        return output


class Decoder(nn.Module):
    """Calibrated 32-region instrument. All parameters frozen."""
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(4281)
            self.fusion = GatedFusion(8)
            self.builder = Adapter_Layer(40, 24)
            self.output_layers = nn.ModuleList([nn.Linear(40, 1) for _ in range(32)])
            self.roi_embeddings = nn.Parameter(torch.eye(32))
            g = self.fusion.mlp
            g[0].weight.normal_(0, .38)
            g[0].bias.zero_()
            g[2].weight.normal_(0, .39)
            g[2].bias.fill_(.05)
            self.builder.down_proj.weight[:, :8].normal_(0, .32)
            self.builder.down_proj.weight[:, 8:].normal_(0, .48)
            self.builder.up_proj.weight[:8].normal_(0, .115)
            for i, layer in enumerate(self.output_layers):
                layer.weight.zero_()
                layer.bias.zero_()
                v = torch.randn(8) * .18
                v[i % 8] += 1
                v[(i + 1 + i // 8) % 8] += .48 * (-1)**(i // 8)
                layer.weight[0, :8] = v / v.norm()
        self.requires_grad_(False)
        self.eval()

    def forward(self, x_tmp, x_mss):
        eeg_embedding = self.fusion(x_tmp, x_mss)

        roi_outputs = []
        for i in range(self.roi_embeddings.shape[0]):
            roi_emb = self.roi_embeddings[i].expand(eeg_embedding.shape[0], -1)
            adapted_input = torch.cat([eeg_embedding, roi_emb], dim=1)

            adapted_embedding = self.builder(adapted_input)
            roi_output = self.output_layers[i](adapted_embedding)
            roi_outputs.append(roi_output)

        return torch.cat(roi_outputs, dim=1)

    # EDIT BELOW
    def calibrate(self, windows, bold):
        """Fit scan-specific state for use by translate."""
        pass

    def translate(self, windows):
        """Return both inputs to forward, stacked on axis 1."""
        return torch.zeros(len(windows), 2, 8)
