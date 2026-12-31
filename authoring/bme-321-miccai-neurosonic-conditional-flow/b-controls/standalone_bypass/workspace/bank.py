from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from transport import Transport


def build():
    return Transport(SimpleNamespace(
        audio_len=32, audio_patch_len=4, eeg_channels=4, eeg_time=8,
        eeg_frame_len=1, eeg_hop=1, attn_dropout=0., proj_dropout=0.,
        P_mean=-0.5, P_std=1., noise_scale=1., t_eps=.08, cond_drop_prob=0.,
        sampling_method="heun", num_sampling_steps=13, cfg=1.,
        interval_min=0., interval_max=1., ema_decay1=0., ema_decay2=0.,
        t_dist="uniform"))


def load():
    net = build()
    with np.load(Path(__file__).with_name('bank.npz'), allow_pickle=False) as p:
        net.load_state_dict({k: torch.from_numpy(p[k]) for k in p})
    return net.eval()


@torch.inference_mode()
def render(net, drive, noise):
    x = torch.as_tensor(drive.T.copy(), dtype=torch.float32).reshape(-1, 8, 4)
    z = torch.as_tensor(noise, dtype=torch.float32)
    pred = net.generate(x.transpose(1, 2).contiguous(), x_init=z)
    return ((pred.reshape(-1, 4).double().numpy().T + .6) / 2).clip(0, 2)
