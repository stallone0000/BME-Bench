"""Four-slot waveform network. See LICENSE."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

def get_torch_trans(heads=8, layers=1, channels=64):
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=channels, nhead=heads, dim_feedforward=64, activation="gelu", dropout=0.0
    )
    return nn.TransformerEncoder(encoder_layer, num_layers=layers, enable_nested_tensor=False)

def Conv1d_with_init(in_channels, out_channels, kernel_size):
    layer = nn.Conv1d(in_channels, out_channels, kernel_size)
    nn.init.kaiming_normal_(layer.weight)
    return layer

class SignalEncoder(nn.Module):
    def __init__(self, in_channels = 1, out_channels = 48, kernel_sizes=[1, 3, 5, 7, 9, 11]):
        super().__init__()

        self.N = out_channels

        self.conv_layers = nn.ModuleList([
            nn.Conv1d(in_channels, out_channels // 6, kernel_size=ks, padding=ks//2)
            for ks in kernel_sizes
        ])

        for layer in self.conv_layers:
            nn.init.kaiming_normal_(layer.weight)

    def forward(self, x):

        outputs = [conv(x) for conv in self.conv_layers]

        concatenated_output = torch.cat(outputs, dim=1)

        return concatenated_output

class DiffusionEmbedding(nn.Module):
    def __init__(self, num_steps, embedding_dim=128, projection_dim=None):
        super().__init__()
        if projection_dim is None:
            projection_dim = embedding_dim
        self.register_buffer(
            "embedding",
            self._build_embedding(num_steps, embedding_dim / 2),
            persistent=False,
        )
        self.projection1 = nn.Linear(embedding_dim, projection_dim)
        self.projection2 = nn.Linear(projection_dim, projection_dim)

    def forward(self, diffusion_step):
        x = self.embedding[diffusion_step]
        x = self.projection1(x)
        x = F.silu(x)
        x = self.projection2(x)
        x = F.silu(x)
        return x

    def _build_embedding(self, num_steps, dim=64):
        steps = torch.arange(num_steps).unsqueeze(1)
        frequencies = 10.0 ** (torch.arange(dim) / (dim - 1) * 4.0).unsqueeze(0)
        table = steps * frequencies
        table = torch.cat([torch.sin(table), torch.cos(table)], dim=1)
        return table

class Backbone(nn.Module):
    def __init__(self, config, device, length, inputdim=1):
        super().__init__()
        self.channels = config["channels"]

        self.diffusion_embedding = DiffusionEmbedding(
            num_steps=config["num_steps"],
            embedding_dim=config["diffusion_embedding_dim"],
        ).to(device)

        self.input_projection_modality_1 = SignalEncoder(out_channels=self.channels).to(device)  
        self.input_projection_modality_2 = SignalEncoder(out_channels=self.channels).to(device)  
        self.input_projection_modality_3 = SignalEncoder(out_channels=self.channels).to(device)  
        self.input_projection_modality_4 = SignalEncoder(out_channels=self.channels).to(device)      

        self.output_projection1_1 = Conv1d_with_init(self.channels, self.channels, 1).to(device)
        self.output_projection1_2 = Conv1d_with_init(self.channels, 1, 1).to(device)

        self.output_projection2_1 = Conv1d_with_init(self.channels, self.channels, 1).to(device)
        self.output_projection2_2 = Conv1d_with_init(self.channels, 1, 1).to(device)

        self.output_projection3_1 = Conv1d_with_init(self.channels, self.channels, 1).to(device)
        self.output_projection3_2 = Conv1d_with_init(self.channels, 1, 1).to(device)

        self.residual_layers = nn.ModuleList(
            [
                ResidualBlock(
                    channels=self.channels,
                    diffusion_embedding_dim=config["diffusion_embedding_dim"],
                    nheads=config["nheads"],
                    device = device,
                )
                for _ in range(config["layers"])
            ]
        )

        self.norm1 = torch.nn.LayerNorm( [self.channels, int(length/4)]).to(device)
        self.norm2 = torch.nn.LayerNorm( [self.channels, int(length/4)]).to(device)
        self.norm3 = torch.nn.LayerNorm( [self.channels, int(length/4)]).to(device)
        self.norm4 = torch.nn.LayerNorm( [self.channels, int(length/4)]).to(device)

    def forward(self, x, diffusion_step, mask, mode, borrow_mode):
        B, inputdim, L = x.shape
        x1 = x[:, :, 0:int(L/4)]
        x2 = x[:, :, int(L/4):int(L/2)]
        x3 = x[:, :, int(L/2):int(3*L/4)]
        x4 = x[:, :, int(3*L/4):L]

        x1 = self.input_projection_modality_1(x1)

        x1 = x1.reshape(B, self.channels, int(L/4))

        x2 = self.input_projection_modality_2(x2)

        x2 = x2.reshape(B, self.channels, int(L/4))

        x3 = self.input_projection_modality_3(x3)

        x3 = x3.reshape(B, self.channels, int(L/4))

        x4 = self.input_projection_modality_4(x4)

        x4 = x4.reshape(B, self.channels, int(L/4))

        x1 = self.norm1(x1)
        x2 = self.norm2(x2)
        x3 = self.norm3(x3)
        x4 = self.norm4(x4)

        x = torch.concat([x1,x2,x3,x4], dim = -1)

        diffusion_emb = self.diffusion_embedding(diffusion_step).squeeze(1)

        skip = []
        for layer in self.residual_layers:
            x, skip_connection = layer(x, diffusion_emb, mask)
            skip.append(skip_connection)
        x = torch.sum(torch.stack(skip), dim=0) / math.sqrt(len(self.residual_layers))
        x = x.reshape(B, self.channels,  L)
        x1 = x[:, :, 0:int(L/4)]
        x2 = x[:, :, int(L/4):int(L/2)]
        x3 = x[:, :, int(L/2):int(3*L/4)]
        x4 = x[:, :, int(3*L/4):L]

        if mode == 0:
            x1 = self.output_projection1_1(x1)
            x1 = F.relu(x1)
            x1 = self.output_projection1_2(x1)
            x = x1
        if mode ==1:
            x2 = self.output_projection2_1(x2)
            x2 = F.relu(x2)
            x2 = self.output_projection2_2(x2)
            x = x2
        if mode ==2:
            x3 = self.output_projection3_1(x3)
            x3 = F.relu(x3)
            x3 = self.output_projection3_2(x3)
            x = x3
        if mode ==3:
            if borrow_mode == 0:
                x4 = self.output_projection1_1(x4)
                x4 = F.relu(x4)
                x4 = self.output_projection1_2(x4)
                x = x4
            elif borrow_mode == 1:
                x4 = self.output_projection2_1(x4)
                x4 = F.relu(x4)
                x4 = self.output_projection2_2(x4)
                x = x4
            else:
                x4 = self.output_projection3_1(x4)
                x4 = F.relu(x4)
                x4 = self.output_projection3_2(x4)
                x = x4

        x = x.reshape(B, inputdim, int(L/4))
        return x

class ResidualBlock(nn.Module):
    def __init__(self, channels, diffusion_embedding_dim, nheads, device):
        super().__init__()
        self.diffusion_projection = nn.Linear(diffusion_embedding_dim, channels).to(device)
        self.cond_projection = Conv1d_with_init(channels, 2 * channels, 1).to(device)
        self.mid_projection = Conv1d_with_init(channels, 2 * channels, 1).to(device)
        self.output_projection = Conv1d_with_init(channels, 2 * channels, 1).to(device)

        self.time_layer = get_torch_trans(heads=nheads, layers=1, channels=channels).to(device)
        self.register_buffer("clock", self.time_embedding(256, channels).T.contiguous().to(device), persistent=False)
        self.device = device

    def forward_time(self, y, base_shape, mask):
        B, channel, L = base_shape
        y = self.time_layer(y.permute(2, 0, 1), mask = mask).permute(1, 2, 0)
        y = y.reshape(B, channel, L).reshape(B, channel, L)
        return y

    def time_embedding(self, pos, d_model=128):
        pe = torch.zeros(pos, d_model)
        position = torch.arange(pos).unsqueeze(1)
        div_term = 1 / torch.pow(10000.0, torch.arange(0, d_model, 2).float() / d_model)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        return pe
    def forward(self, x, diffusion_emb, mask):
        B, channel, L = x.shape
        base_shape = x.shape
        diffusion_emb = self.diffusion_projection(diffusion_emb).unsqueeze(-1)

        y = x + diffusion_emb + self.clock
        y = self.forward_time(y, base_shape, mask.to(self.device))
        y = self.mid_projection(y)

        time_info = self.cond_projection(self.clock.unsqueeze(0))
        y = y + time_info

        gate, filter = torch.chunk(y, 2, dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filter)
        y = self.output_projection(y)

        residual, skip = torch.chunk(y, 2, dim=1)
        x = x.reshape(base_shape)
        residual = residual.reshape(base_shape)
        skip = skip.reshape(base_shape)
        return (x + residual) / math.sqrt(2.0), skip
    