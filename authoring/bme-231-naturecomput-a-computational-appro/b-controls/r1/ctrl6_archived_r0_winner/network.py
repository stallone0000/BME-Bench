"""Regional population coupling port."""
import numpy as np

import column


def project(source, weights):
    """Total arriving excitation in Hz. Last two axes are target, source."""
    return np.sum(source * weights, axis=-1)


def replay(batch, theta):
    """Run the connected protocol with the inferred column parameters."""
    start = batch["start"]
    subjects, regions, _ = start.shape
    inputs = np.stack((batch["sham"], batch["probe"]), axis=2)
    steps = inputs.shape[-1]
    output = np.empty((subjects, regions, 2, steps, 3), dtype=np.float64)
    history = np.empty((steps + 1, subjects, regions, 2), dtype=np.float64)
    history[0] = start[..., 0, None]
    state = tuple(np.broadcast_to(start[..., k, None], (subjects, regions, 2))
                  for k in range(3))
    parameters = tuple(theta[..., p, None] for p in range(4))
    subject = np.arange(subjects)[:, None, None]
    source = np.arange(regions)[None, None, :]
    lag = batch["lag"]
    weight = batch["weight"]
    for step in range(steps):
        tick = np.maximum(0, step - lag)
        arriving = history[tick, subject, source]
        drive = inputs[..., step] + np.einsum("bts,btsa->bta", weight, arriving)
        state = column.advance(state, parameters, drive)
        output[..., step, :] = np.stack(state, axis=-1)
        history[step + 1] = state[0]
    return output
