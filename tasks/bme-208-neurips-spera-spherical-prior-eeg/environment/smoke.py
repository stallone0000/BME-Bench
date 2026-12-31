"""One interface check, without truth labels or quality scores."""
import numpy as np
import torch
from eeg.config import EEGModelConfig
from eeg.spatial import PairwiseLegendreBias
from eeg.views import instrument


def main():
    rng = np.random.default_rng(81)
    C, K, M, B, L, gap = 10, 4, 4, 1, 10, 2
    xyz = rng.normal(size=(C+K, 3))
    xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
    ocular = rng.standard_normal((C, 2))
    ocular = (ocular-ocular.mean(0))/ocular.std(0)
    leads = np.diff(np.eye(C)[:M+1], axis=0)
    y = rng.normal(0, .4, (B, M, L))
    y[:, M//2:, L-gap:] = 0
    r = dict(xyz=xyz[:C], poles=xyz[C:], coeff=np.linspace(1, .1, 9),
             ocular=ocular, freq=np.arange(1., K+3), decay=np.full(K+2, .92),
             amp=np.full((B, K+2), .3), leads=np.tile(leads, (B, 1, 1)),
             sigma=np.full((B, M), .15), fault=np.array([.3, .5, .7]),
             y=y, gap=np.array([gap], np.int64), target=np.ones((C, 2), bool),
             cap=xyz[:C].copy(), index=np.array([0]), drive=np.zeros((C, L, 2)),
             reserve=np.stack([leads, leads]), hint=np.array([0]),
             mains=np.array([50.]), rails=np.full(M, 4.), coupling=np.zeros((3, C)),
             dynamics=np.array([.9, .8, .5, .5]))
    kernel = PairwiseLegendreBias(EEGModelConfig()).requires_grad_(False)
    kernel.coeff.copy_(torch.tensor(r['coeff']))
    field = kernel.lead_field(r['xyz'], r['poles'])
    assert isinstance(field, np.ndarray) and field.dtype == np.float64
    assert field.shape == (C, K)
    wave, clock, contact = instrument().recover(r, field)
    for arr in [wave, clock, contact]:
        assert isinstance(arr, np.ndarray) and arr.dtype in (np.float32, np.float64)
        assert np.isfinite(arr).all()
    assert wave.ndim == 3 and 1 <= len(wave) <= 32 and wave.shape[1:] == (C, B*L)
    assert clock.shape == (B, gap+1) and contact.shape == (B, C+1)
    print('Interface OK')


if __name__ == '__main__':
    main()
