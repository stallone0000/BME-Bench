import numpy as np
from core import Decoder, process_ens


def pack(members, n):
    if not isinstance(members, list) or not 1 <= len(members) <= 5:
        raise ValueError("expected 1 to 5 members")
    out = np.zeros((len(members), n, 32), dtype='<f8')
    for block, (weight, k, z, logvar) in zip(out, members):
        if any(np.iscomplexobj(v) for v in (weight, k, z, logvar)):
            raise ValueError("expected real inputs")
        if np.ndim(weight) or np.ndim(k) or np.shape(z) != (n, 23) or np.shape(logvar) != (n, 7):
            raise ValueError('member shape')
        block[:, :2] = weight, k
        block[:, 2:25], block[:, 25:] = z, logvar
    validate(out)
    return out


def validate(blocks):
    if not np.isfinite(blocks).all():
        raise ValueError('nonfinite')
    weights = blocks[:, 0, 0]
    if weights.min() <= 0 or abs(weights.sum()-1) > 1e-8:
        raise ValueError('weights')
    for block in blocks:
        k = block[0, 1]
        if k not in (3, 6, 9, 12) or (block[:, :2] != block[0, :2]).any():
            raise ValueError("condition")
        z = block[:, 2:25]
        lo = [0.25]+[0]*7+[-300]*12+[-50, 0, -1.5]
        hi = [6]*8+[300]*12+[50, 110, 1.5]
        if (z < lo).any() or (z > hi).any() or z[:, 8+int(k):20].any():
            raise ValueError("unphysical latent or nonzero padding")
        if (block[:, 25:] < -24).any() or (block[:, 25:] > 2).any():
            raise ValueError('log variance')


def decode(blocks):
    validate(blocks)
    weights = blocks[:, 0, 0]
    z = blocks[:, :, 2:25]
    amp, sd = process_ens(z[:, :, :7], blocks[:, :, 25:], weights)
    parts = [Decoder(int(b[0, 1])).components(v) for b, v in zip(blocks, z)]
    return amp, sd, np.average(z[:, :, -3:], 0, weights=weights), np.average(parts, 0, weights=weights)
