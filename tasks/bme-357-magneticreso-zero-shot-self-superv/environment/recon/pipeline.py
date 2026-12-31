"""Fixed acquisition convention and scan-local training."""
import numpy as np
import torch
from .models.zeroshot_net import Stage
from .losses import MixL1L2Loss
from .data.ssdu_subsample import SSDUUniformMask


def modulation(shot, params):
    h, w = shot.shape
    ky, kz = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(h)),
                         np.fft.fftshift(np.fft.fftfreq(w)), indexing="ij")
    dy, dz, phase = params[shot.clip(min=0)].transpose(2, 0, 1)
    return np.exp(1j*(phase - 2*np.pi*(ky*dy + kz*dz))).astype(np.complex64)


def features(y, sens, shot, sigma):
    from .data.transforms import align
    from .models.resnet import regularize
    p = np.asarray(align(y.copy(), sens.copy(), shot.copy(), sigma))
    if p.shape != (int(shot.max())+1, 3) or not np.isrealobj(p):
        raise ValueError("shot output")
    p = p.astype(np.float64)
    if not np.isfinite(p).all() or p[0].any() or (abs(p) > [3, 3, 1.5]).any():
        raise ValueError("invalid calibration")
    corrected = y * modulation(shot, p).conj()
    bank = np.asarray(regularize(corrected, sens, shot, sigma))
    if bank.shape != (3, len(y), *shot.shape) or not np.iscomplexobj(bank):
        raise ValueError("feature output")
    bank = bank.astype(np.complex64)
    if not np.isfinite(bank).all():
        raise ValueError("invalid features")
    return p, bank


def partitions(y, shot):
    omega = (shot >= 0)[None, ..., None].astype(int)
    split = SSDUUniformMask(center_block=(5, 5))
    def cut(m, seed):
        a, b = split(y[len(y)//2] * m[0, ..., 0], m, rho=.16, seed=seed)
        return a, b
    fit, val = cut(omega, 71)
    for keep, target in [cut(fit, 123), cut(fit, 431), (fit, val), (omega, omega*0)]:
        yield keep[0, ..., 0].astype(bool), target[0, ..., 0].astype(bool)


def reconstruct(y, sens, shot, sigma, compute=features):
    def ri(a):
        return torch.view_as_real(torch.from_numpy(np.ascontiguousarray(a)))
    s = ri(sens)
    cache = []
    for keep, target in partitions(y, shot):
        p, bank = compute(y*keep, sens, np.where(keep, shot, -1), sigma)
        aligned = y * modulation(shot, p).conj()
        mask = torch.from_numpy(keep)[None, None, ..., None].expand(len(y), -1, -1, -1, -1)
        inputs = (ri(aligned*keep), mask, s, ri(bank)[:, :, None])
        cache.append((inputs, torch.from_numpy(target), torch.from_numpy(aligned*target)))

    stage, loss = Stage(), MixL1L2Loss()
    def risk(item):
        inputs, mask, ref = item
        return loss(torch.view_as_complex(stage(*inputs)[1])*mask, ref)

    best = np.inf
    moments = [[0., 0.] for _ in stage.parameters()]
    for step in range(7):
        with torch.no_grad():
            value = risk(cache[2]).item()
            if value < best:
                best = value
                checkpoint = {k: v.clone() for k, v in stage.state_dict().items()}
        if step == 6:
            break
        stage.zero_grad()
        risk(cache[step % 2]).backward()
        with torch.no_grad():
            for param, state in zip(stage.parameters(), moments):
                g = param.grad
                state[0] = .9*state[0] + .1*g
                state[1] = .999*state[1] + .001*g.square()
                lr = .26*(1-.1*step)*np.sqrt(1-.999**(step+1))/(1-.9**(step+1))
                param.addcdiv_(state[0], state[1].sqrt()+1e-8, value=-lr)
    stage.load_state_dict(checkpoint)
    with torch.no_grad():
        result = torch.view_as_complex(stage(*cache[-1][0])[0]).numpy()
    return result, p
