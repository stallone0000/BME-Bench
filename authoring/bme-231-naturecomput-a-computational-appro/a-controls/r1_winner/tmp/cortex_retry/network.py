"""Regional population coupling port."""
import numpy as np

import column


def project(source, weights):
    """Total arriving excitation in Hz. Last two axes are target, source."""
    return np.sum(source * weights, axis=-1)


def replay(batch, theta):
    """Run both arms from the conditioned state at tract reconnection."""
    subjects, regions, steps = batch['sham'].shape
    out = np.empty((subjects, regions, 2, steps, 3), dtype=np.float64)
    sources = np.arange(regions)[None, None, :]
    for first in range(0, subjects, 16):
        selected = slice(first, first + 16)
        use = batch['use'][selected]
        refill = -np.expm1(-2.5 / batch['recovery'][selected])
        params = np.moveaxis(theta[selected], -1, 0)
        state, available, active = column._condition(
            params, batch['initial'][selected], batch['drive'][selected], use, refill)
        state = column._boundary(state, np.moveaxis(batch['start'][selected], -1, 0))
        state = tuple(np.broadcast_to(component[..., None], component.shape + (2,))
                      for component in state)
        available = available[..., None]
        active = active[..., None]
        params = params[..., None]
        weights = batch['weight'][selected]
        delays = batch['lag'][selected]
        inputs = np.stack((batch['sham'][selected], batch['probe'][selected]), axis=-1)
        history = np.empty((use.shape[0], steps, regions, 2))
        subject_index = np.arange(use.shape[0])[:, None, None]
        history[:, 0] = available * state[0]
        for tick in range(steps):
            emission = np.maximum(0, tick - delays)
            sent = history[subject_index, emission, sources]
            arriving = np.einsum('bts,btsa->bta', weights, sent)
            state, available, active = column._tick(
                state, available, active, params, inputs[:, :, tick] + arriving,
                use[..., None], refill[..., None])
            out[selected, :, :, tick, :] = np.stack(state, axis=-1)
            if tick + 1 < steps:
                history[:, tick + 1] = available * state[0]
    return out
