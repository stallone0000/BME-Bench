"""Fixed instrument interface."""
from pathlib import Path

import numpy as np
import torch

import frames
import gait
from encoder import CNN_BiLSTM

torch.set_num_threads(2)
torch.manual_seed(0)
net = CNN_BiLSTM(18, 32, 24, 24, 1, .05, 2, 3, 24, 16)
weights = np.load(Path(__file__).with_name("source.npy"))
mean, scale = weights[:18], weights[18:36]
pos = 36
for v in net.state_dict().values():
    end = pos + v.numel()
    v.copy_(torch.from_numpy(weights[pos:end]).reshape(v.shape))
    pos = end
assert pos == len(weights)
net.eval()


@torch.inference_mode()
def predict(x):
    n = len(x)
    starts = gait.build_window_starts(n, 64, 48)
    chunks = np.stack([gait.make_padded_window(x.reshape(n, 18), s, 64)[0] for s in starts])
    windows = gait.standardize_3d(chunks, mean, scale)
    pred = net(torch.from_numpy(windows)).numpy()
    records = {0: dict(pred_sum=np.zeros((n, 2)), pred_count=np.zeros((n, 1)))}
    meta = [dict(gait_id=0, local_start=s, local_end=s+64, valid_len=64) for s in starts]
    gait.fill_predictions_back(records, meta, pred)
    gait.finalize_predictions(records)
    return records[0]["pred_full"].astype(float)


def checked(v, shape):
    if not isinstance(v, np.ndarray) or v.dtype.kind != 'f' or v.shape != shape or not np.isfinite(v).all():
        raise ValueError("Invalid output")
    return v.astype(float, copy=True)


def run(samples, q, stamps, lab, forces):
    x = frames.world(samples, q)
    n = len(x)
    t = np.arange(n)
    times = checked(frames.synchronize(x.copy(), stamps.copy(), lab.copy(), forces.copy()), (n, 2))
    delta = np.diff(times, axis=0)
    if np.max(abs(times-t[:, None])) > 25 or delta.min() < .75 or delta.max() > 1.25:
        raise ValueError("Invalid time map")
    for j, ts in enumerate([t, *times.T]):
        for a in x[:, j].T:
            ok = np.isfinite(a)
            a[:] = np.interp(t, ts[ok], a[ok])
    prior = predict(x)
    correction = checked(gait.reconstruct(x, prior.copy(), lab, forces, predict(lab)), prior.shape)
    return times, prior + correction
