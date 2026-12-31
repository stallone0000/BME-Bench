"""Regional pulse interface. Modified for CPU inference. See LICENSE."""
import numpy as np
import pywt
import torch
from torch import nn


def _analysis(x):
    a, *d = pywt.wavedec(x.numpy(), 'coif6', level=3, mode='zero')
    return torch.from_numpy(a), [torch.from_numpy(v) for v in reversed(d)]


def _synthesis(bands):
    a, d = bands
    values = [a.numpy()] + [v.numpy() for v in reversed(d)]
    return torch.from_numpy(pywt.waverec(values, 'coif6', mode='zero'))


class PulseSeries(nn.Module):
    def __init__(self, seq_len):
        super(PulseSeries, self).__init__()
        self.seq_len = seq_len
        self.epsilon = 1e-5
        self.dwt = _analysis
        self.idwt = _synthesis
        self.dwt_ratio = nn.Parameter(
            torch.clamp(torch.full((1, 1), 0.20, dtype=torch.float64), min=0., max=1.)
        )
    def forward(self, x):
        norm_x,_,_ = self._norm(x)
        norm_x = self._ewma_filter(norm_x)
        ac, dc_list = self.dwt(x.unsqueeze(1))
        ac = ac.squeeze(1)
        norm_ac, mac, sac = self._norm(ac)
        norm_ac = self._ewma_filter(norm_ac)
        norm_dc, m_list, s_list = [], [], []
        for dc in dc_list:
            dc = dc.squeeze(1)
            norm_dc_part, mdc, sdc = self._norm(dc)
            norm_dc_part = self._ewma_filter(norm_dc_part)
            norm_dc.append(norm_dc_part)
            m_list.append(mdc)
            s_list.append(sdc)
        freq_x = self.idwt([norm_ac.unsqueeze(1), [d.unsqueeze(1) for d in norm_dc]]).squeeze(1)
        dwt_r, time_r = self.dwt_ratio, 1 - self.dwt_ratio
        combined_x = norm_x * time_r + freq_x * dwt_r
        return combined_x
    def _norm(self, x):
        sample_mean = torch.mean(x, dim=(1), keepdim=True)
        sample_std = torch.std(x, dim=1, correction=0, keepdim=True)
        x = (x - sample_mean) / (sample_std + self.epsilon)
        return x, sample_mean, sample_std
    def _ewma_filter(self, y, alpha=0.8):
        z = torch.zeros_like(y)
        z[:, 0] = y[:, 0]
        for i in range(1, y.shape[1]):
            z[:, i] = alpha * y[:, i] + (1 - alpha) * z[:, i-1]
        return z

    # EDIT BELOW
    @staticmethod
    def recover(regions, context):
        p = regions.mean(axis=0)
        p = np.clip(p - p.mean(),-4*p.std(),4*p.std())
        return (p - p.mean()) / max(1e-12, p.std())
