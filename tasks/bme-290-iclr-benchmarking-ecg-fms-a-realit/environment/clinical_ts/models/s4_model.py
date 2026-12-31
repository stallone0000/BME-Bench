__all__ = ['S4Model']
import torch.nn as nn
from clinical_ts.models.s42 import S4 as S42

class S4Model(nn.Module):

    def __init__(self, d_input, d_output, d_state=64, d_model=512, n_layers=4, dropout=0.2, prenorm=False, l_max=1024, transposed_input=True, bidirectional=True, layer_norm=True, pooling=True):
        super().__init__()
        self.prenorm = prenorm
        self.transposed_input = transposed_input
        if d_input is None:
            self.encoder = nn.Identity()
        else:
            self.encoder = nn.Conv1d(d_input, d_model, 1) if transposed_input else nn.Linear(d_input, d_model)
        self.s4_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        for _ in range(n_layers):
            self.s4_layers.append(S42(d_state=d_state, l_max=l_max, d_model=d_model, bidirectional=bidirectional, postact='glu', dropout=dropout, transposed=True))
            self.layer_norm = layer_norm
            if layer_norm:
                self.norms.append(nn.LayerNorm(d_model))
            else:
                self.norms.append(nn.BatchNorm1d(d_model))
            self.dropouts.append(nn.Dropout1d(dropout))
        self.pooling = pooling
        if d_output is None:
            self.decoder = None
        else:
            self.decoder = nn.Linear(d_model, d_output)

    def forward(self, x, rate=1.0):
        """
        Input x is shape (B, d_input, L) if transposed_input else (B, L, d_input)
        """
        x = self.encoder(x)
        if self.transposed_input is False:
            x = x.transpose(-1, -2)
        for layer, norm, dropout in zip(self.s4_layers, self.norms, self.dropouts):
            z = x
            if self.prenorm:
                z = norm(z.transpose(-1, -2)).transpose(-1, -2) if self.layer_norm else norm(z)
            z, _ = layer(z, rate=rate)
            z = dropout(z)
            x = z + x
            if not self.prenorm:
                x = norm(x.transpose(-1, -2)).transpose(-1, -2) if self.layer_norm else norm(z)
        x = x.transpose(-1, -2)
        if self.pooling:
            x = x.mean(dim=1)
        if self.decoder is not None:
            x = self.decoder(x)
        if not self.pooling and self.transposed_input is True:
            x = x.transpose(-1, -2)
        return x
