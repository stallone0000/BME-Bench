"""Fixed instrument calibration and model entry points."""
import torch
import numpy as np
from experts import MoELayer_time, MoELayer


def linear_channel(expert, weights):
    # A signed pair through GELU implements one calibrated linear channel.
    expert[0].weight[0] = weights
    expert[0].weight[1] = -weights
    expert[2].weight[0, 0] = 1.
    expert[2].weight[0, 1] = -1.


@torch.no_grad()
def calibrate(raw, network):
    # Echo log amplitudes, navigator, polarity and time tag.
    echoes, navigator, polarity, te, gain = map(torch.as_tensor, raw)
    T, V, _ = echoes.shape
    time = MoELayer_time(6, 2, T).double()
    spatial = MoELayer(7, 2, 6).double()
    for model in (time, spatial):
        for param in model.parameters():
            param.zero_()
    tau = torch.arange(T, dtype=torch.float64)
    time.gate_time.weight[:, 5] = 2*tau
    time.gate_time.bias[:] = -tau.square()
    time.gate_check.weight[:, 4] = torch.tensor([-1., 1.])
    w = te - te.mean(1, keepdim=True)
    w = w / w.square().sum(1, keepdim=True)
    for k, expert in enumerate(time.experts_times):
        linear_channel(expert, torch.cat((w[k], torch.zeros(3))))
    for k, expert in enumerate(time.experts_check):
        linear_channel(expert, torch.tensor([0., 0., 0., 1.-2*k, 0., 0.]))
    tokens = torch.cat((echoes, navigator[...,None], polarity[:,None,None].expand(T,V,1),
                        tau[:,None,None].expand(T,V,1)), 2)
    response = time(tokens)[..., :1]
    spatial.gate.weight[:,1:] = torch.eye(6)
    for k, expert in enumerate(spatial.experts):
        linear_channel(expert, torch.tensor([1./float(gain[k])] + [0.]*6, dtype=torch.float64))
    membership = torch.eye(6, dtype=torch.float64)[network].expand(T,V,6)
    return spatial(torch.cat((response, membership), 2))[...,0].numpy().copy()


def reconstruct(signal, scan):
    from Connect_gen import Conn_gen
    from Connect_gen_f import generator
    engine = Conn_gen()
    series, context = engine.coff(signal, scan)
    epochs = series.reshape(5, len(series)//5, -1)
    raw = np.concatenate([engine.batch_corrcoef(series[None]),
                          engine.batch_corrcoef(epochs)])
    final, repeat = generator()(raw, scan, series, context)
    return series, raw, final, repeat
