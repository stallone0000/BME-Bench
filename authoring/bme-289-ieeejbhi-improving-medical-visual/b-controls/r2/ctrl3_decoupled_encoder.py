"""Control 3: decoupled/static naive baseline encoder (ignores dual programs, pulses, priors)."""
# APPEND_TO_ENCODER
import math
import numpy as np

_Y, _X = np.mgrid[:64, :64].astype(np.float64)

def _encode_outputs(maps_4, masses_4, probs_4):
    # maps_4: (B, 4, 4096) prob distributions summing to 1
    B = maps_4.shape[0]
    queries = np.zeros((B, 4, 8), dtype=np.float32)
    for k in range(4):
        queries[:, k, k] = math.sqrt(8.0)
    keys = np.zeros((B, 4096, 8), dtype=np.float32)
    for k in range(4):
        keys[:, :, k] = np.log(np.maximum(maps_4[:, k, :], 1e-12)).astype(np.float32)
    mass = np.clip(masses_4, 0.0, 30.0).astype(np.float32)
    visual = np.zeros((B, 5, 8), dtype=np.float32)
    for k in range(5):
        visual[:, k, k] = 1.0
    words = np.full((B, 4, 8), -8.0, dtype=np.float32)
    p = np.clip(probs_4, 1e-4, 1.0 - 1e-4)
    for j in range(4):
        words[:, j, j] = (0.1 * np.log(p[:, j])).astype(np.float32)
        words[:, j, 4] = (0.1 * np.log(1.0 - p[:, j])).astype(np.float32)
    return queries, keys, mass, words, visual

def propose(cal_images, cal_reports, images, reports):
    B = len(images)
    maps = np.zeros((B, 4, 4096), dtype=np.float64)
    masses = np.zeros((B, 4), dtype=np.float64)
    probs = np.zeros((B, 4), dtype=np.float64)
    for i in range(B):
        img = images[i].astype(np.float64)
        for j in range(4):
            cx, cy, s1, s2, th, a = reports[i, j].astype(np.float64)
            dx = _X - cx
            dy = _Y - cy
            c, s = np.cos(th), np.sin(th)
            r = dx * c + dy * s
            t = -dx * s + dy * c
            g = np.exp(-0.5 * ((r / max(s1, 0.5)) ** 2 + (t / max(s2, 0.5)) ** 2))
            gsum = float(g.sum()) + 1e-12
            maps[i, j] = (g / gsum).reshape(-1)
            resp = float((img * g).sum() / ((g * g).sum() + 1e-12))
            masses[i, j] = min(27.5, max(0.0, a * gsum))
            probs[i, j] = 1.0 / (1.0 + math.exp(-(resp - 0.025) / 0.02))
    return _encode_outputs(maps, masses, probs)
