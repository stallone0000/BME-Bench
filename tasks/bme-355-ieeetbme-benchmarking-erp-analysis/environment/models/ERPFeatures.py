import torch
import torch.nn as nn
from layers.ERP_Feature import erp_agnostic_feature_extractor


import numpy as np
from layers.ERP_Feature import separate
from data_provider.uea import normalize_batch_ts

class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.sampling_rate = configs.sampling_rate

        self.encoder = erp_agnostic_feature_extractor
        if self.task_name == "paired":
            self.projection = nn.Identity()

        if self.task_name == 'supervised':
            self.projection = nn.Linear(configs.enc_in*91, configs.num_class)

    def supervised(self, x_enc, x_mark_enc):
        enc_out = self.encoder(x_enc, fs=self.sampling_rate)  # (batch_size, features, enc_in)
        enc_out = enc_out.reshape(enc_out.shape[0], -1)  # (batch_size, features * enc_in)

        output = self.projection(enc_out)  # (batch_size, num_classes)
        return output

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == "paired":
            x, gap, rest, atlas, labels = x_enc
            signal, state = separate(x, gap, rest, atlas, labels)
            assert isinstance(signal, np.ndarray) and signal.shape == (len(x), 2, 200, 8)
            signal = np.asarray(signal, dtype=np.float64).copy()
            z = normalize_batch_ts(signal.reshape(-1, 200, 8))
            f = self.supervised(torch.from_numpy(z), None).numpy().reshape(len(x), 2, 91, 8)
            return signal, readout(f, state)
        if self.task_name == "supervised":
            dec_out = self.supervised(x_enc, x_mark_enc)
            return dec_out  # [B, N]
        else:
            raise ValueError("Task name not recognized or not implemented within the ManualFeature model")


# === editable extension ===
def readout(features, state):
    """Return target probabilities for both stimuli, shape (N, 2)."""
    raise NotImplementedError("Implement stimulus readout")
