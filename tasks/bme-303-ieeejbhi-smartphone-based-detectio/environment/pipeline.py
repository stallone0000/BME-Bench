import numpy as np
import torch
from util.dataset import Recording
from util.utils import features
from models.ast_ftms import FrequencyTransfer


def check(a, shape, low, high):
    a = np.asarray(a)
    if a.dtype.kind != 'f' or a.shape != shape or not np.all((low <= a) & (a <= high)):
        raise ValueError('invalid tensor')
    return a.astype(np.float64)


def render(source, target, moments=None):
    x = torch.from_numpy(np.stack([source, target]))[:, None]
    if moments is not None:
        moments = tuple(torch.tensor(v, dtype=x.dtype) for v in moments)
    out = FrequencyTransfer()(x, torch.tensor([1, 0]), 0.8, moments)
    assert torch.equal(out[1], x[1])
    return out[0, 0].numpy()


def process(phone, scope):
    rec = Recording()
    wave = check(rec.recover(phone.copy(), scope.copy()), (12000,), -1, 1)
    observed = features(rec.align(phone)[0])
    source = features(scope)
    recovered = features(wave)
    m, s = FrequencyTransfer().estimate(source.copy(), observed, recovered, phone.copy(), wave.copy())
    moments = check(m, (128,), -20, 30), check(s, (128,), 0.00099, 20)
    return wave, moments
