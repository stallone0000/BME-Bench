from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbedLayer(nn.Module):
    def __init__(self, hidden_dim, hidden_inner_dim, layer_norm_size, dropout_ratio) -> None:
        super(EmbedLayer, self).__init__()
        self.hidden_dim = hidden_dim
        self.hidden_inner_dim = hidden_inner_dim
        self.layer_norm_size = layer_norm_size
        self.dropout_ratio = dropout_ratio

        self.up_sample = nn.Conv1d(
            self.hidden_dim, self.hidden_inner_dim, kernel_size=3, stride=1, padding=1
        )
        self.layer_norm1 = nn.LayerNorm(self.layer_norm_size, elementwise_affine=False)
        self.affine1 = nn.Conv1d(
            self.hidden_inner_dim, self.hidden_inner_dim, kernel_size=1, stride=1, padding=0
        )
        self.down_sample = nn.ConvTranspose1d(
            self.hidden_inner_dim, self.hidden_dim, kernel_size=3, stride=1, padding=1
        )
        self.layer_norm2 = nn.LayerNorm(self.layer_norm_size, elementwise_affine=False)
        self.affine2 = nn.Conv1d(
            self.hidden_dim, self.hidden_dim, kernel_size=1, stride=1, padding=0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up_sample(x)
        x = self.layer_norm1(x)
        x = x + self.affine1(x)
        x = nn.GELU()(x)
        x = nn.Dropout(self.dropout_ratio)(x)
        x = self.down_sample(x)
        x = self.layer_norm2(x)
        x = x + self.affine2(x)
        return x


class Encoder(nn.Module):
    def __init__(self, args):
        super(Encoder, self).__init__()
        self.args = args
        self.hidden_dim = args.enc_hidden_dim
        self.hidden_inner_dim = args.enc_hidden_inner_dim
        self.num_layers = args.enc_num_layers
        self.num_rppg = args.num_rppg
        self.vq_dim = args.vq_token_dim
        self.vq_num = args.num_rppg // 4
        self.dropout_ratio = args.enc_dropout_ratio

        self.start_embed = nn.Conv1d(1, self.hidden_dim, kernel_size=1, stride=1, padding=0)
        self.embed_layer = EmbedLayer(
            self.hidden_dim, self.hidden_inner_dim, self.num_rppg, self.dropout_ratio
        )
        self.layers = nn.ModuleList([self.embed_layer for _ in range(self.num_layers)])
        self.feature_token = nn.Conv1d(
            self.hidden_dim, self.vq_dim, kernel_size=5, stride=4, padding=2
        )  # /4 downsample
        self.norm_layer = nn.LayerNorm(self.vq_num, elementwise_affine=False)
        self.affine = nn.Conv1d(self.vq_dim, self.vq_dim, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor):  # x : [B, T]
        x = x.unsqueeze(1)  # x : [B, 1, T]
        x = self.start_embed(x)  # x : [bs, enc_hidden_dim, num_rppg]
        for layer in self.layers:
            x = layer(x)
        x = self.feature_token(x)  # x : [bs, vq_dim, vq_num]
        x = self.norm_layer(x)  # x : [bs, vq_dim, vq_num]
        x = x + self.affine(x)  # x : [bs, vq_dim, vq_num]
        return x.transpose(1, 2).flatten(0, 1)  # x : [bs*vq_num, vq_dim]


class Decoder(nn.Module):
    def __init__(self, args):
        super(Decoder, self).__init__()
        self.args = args
        self.hidden_dim = args.dec_hidden_dim
        self.hidden_inner_dim = args.dec_hidden_inner_dim
        self.num_layers = args.dec_num_layers
        self.num_rppg = args.num_rppg
        self.vq_dim = args.vq_token_dim
        self.vq_num = args.num_rppg
        self.dropout_ratio = args.dec_dropout_ratio

        self.start_embed = nn.Conv1d(
            self.vq_dim, self.hidden_dim, kernel_size=1, stride=1, padding=0
        )
        self.embed_layer = EmbedLayer(
            self.hidden_dim, self.hidden_inner_dim, self.vq_num // 4, self.dropout_ratio
        )
        self.layers = nn.ModuleList([self.embed_layer for _ in range(self.num_layers)])
        self.recover_token = nn.ConvTranspose1d(
            self.hidden_dim, 1, kernel_size=5, stride=4, padding=2, output_padding=3
        )  # *4 upsample
        self.norm_layer = nn.LayerNorm(self.num_rppg, elementwise_affine=False)
        self.affine = nn.Conv1d(1, 1, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor):  # x : [bs * $vq_token_num$, vq_token_dim]
        x = x.view(-1, self.vq_num // 4, self.vq_dim)  # x : [bs, vq_token_num, vq_token_dim]
        x = x.transpose(1, 2)  # x : [bs, vq_token_dim, vq_token_num]
        x = self.start_embed(x)  # x : [bs, dec_hidden_dim, vq_token_num]
        for layer in self.layers:
            x = layer(x)
        x = self.recover_token(x)  # x : [bs, 1, num_rppg]
        x = self.norm_layer(x)  # x : [bs, 1, num_rppg]
        x = x + self.affine(x)  # x : [bs, 1, num_rppg]
        return x.squeeze(1)  # x : [bs, num_rppg]


class PulseCodec(nn.Module):
    def __init__(self, args):
        super(PulseCodec, self).__init__()
        ## hyperparameters
        self.args = args
        self.token_class_num = args.token_class_num
        self.vq_token_dim = args.vq_token_dim
        self.fmix_rate = args.fmix_rate

        ## network module
        self.encoder = Encoder(args)
        self.decoder = Decoder(args)
        ## codebook module
        self.codebook = nn.Embedding(self.token_class_num, self.vq_token_dim)

        ## init
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, rppg):
        return self.synthesize(self.encoder(rppg))

    def synthesize(self, encode_feat):
        distances = (
            torch.sum(encode_feat**2, dim=1, keepdim=True)
            + torch.sum(self.codebook.weight**2, dim=1)
            - 2 * torch.matmul(encode_feat, self.codebook.weight.t())
        )

        encoding_indices = torch.argmin(distances, dim=1)  # [bs * $vq_token_num$]
        encodings = torch.zeros(
            encoding_indices.shape[0], self.token_class_num, device=encode_feat.device
        )  # [bs * $vq_token_num$, token_class_num]
        encodings.scatter_(
            1, encoding_indices.unsqueeze(1), 1
        )  # [bs * $vq_token_num$, token_class_num]

        part_token_feat = torch.matmul(
            encodings, self.codebook.weight
        )  # [bs * $vq_token_num$, vq_token_dim]

        e_latent_loss = 0.25 * F.mse_loss(part_token_feat.detach(), encode_feat) + F.mse_loss(
            encode_feat.detach(), part_token_feat
        )
        part_token_feat = encode_feat + (part_token_feat - encode_feat).detach()

        # Decoder of Tokenizer, Recover the rppg.
        recovered_rppg = self.decoder(part_token_feat)  # [bs, seq_len]

        # Use the negative squared distances as differentiable logits for the
        # code-query classification loss.  Hard indices are still used above
        # for vector quantization and reconstruction.
        code_logits = -distances
        return recovered_rppg, code_logits, e_latent_loss

    def estimate(self, traces, gain, lag):
        # BEGIN SUBMISSION
        # Average the tissue traces with equal weights.
        return traces[:, gain > 0].mean(axis=1)
        # END SUBMISSION


def instrument():
    args = SimpleNamespace(
        num_rppg=300,
        vq_token_dim=16,
        token_class_num=64,
        enc_hidden_dim=24,
        enc_hidden_inner_dim=32,
        enc_num_layers=2,
        dec_hidden_dim=24,
        dec_hidden_inner_dim=32,
        dec_num_layers=1,
        enc_dropout_ratio=0.0,
        dec_dropout_ratio=0.0,
        fmix_rate=0.0,
    )
    model = PulseCodec(args)
    data = torch.from_numpy(np.load(Path(__file__).with_name("calibration.npy")))
    assert data.numel() == sum(p.numel() for p in model.parameters())
    nn.utils.vector_to_parameters(data, model.parameters())
    return model.requires_grad_(False).eval()
