import json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit
from scipy.ndimage import gaussian_filter, map_coordinates

sys.path.insert(0, '/eval')
from multiplicative import REGIMES, sweep_pair

sys.path.insert(0, '/workspace')
from src.pipeline import calibrate
from src.engine import adapt, deploy, warp_image_with_flow

torch.set_num_threads(1)

names = ('lateral','axial','torsion','compression','flexure','decorrelation',
         'shadow','gain','weak_capsule','double_echo','lobulated','drift', *REGIMES)
y, x = np.indices((80, 96), dtype=float)
x -= 47.5
y -= 39.5

def gen_case(add_seed, mult_seed, kind, j, idx_global):
    if kind in REGIMES:
        return sweep_pair(mult_seed, kind, j)
    r = np.random.default_rng(add_seed + 107 * idx_global)
    mix = np.linalg.qr(r.normal(size=(12, 12)))[0]
    coeff = r.normal(size=12)
    coeff[:6] *= .63 / np.linalg.norm(coeff[:6])
    coeff[6:] *= (.80 if kind == 'drift' else .55) / np.linalg.norm(coeff[6:])

    def sweep(n):
        a, b = r.uniform(23, 28), r.uniform(17, 21)
        cx, cy = r.uniform(-3, 3, 2)
        phases = r.uniform(-np.pi, np.pi, 14)
        def field(s):
            f = gaussian_filter(r.normal(size=(144, 160)), s)
            return f / f.std()
        scatter = [field(1.23) for _ in range(2)]
        rows, flows = [], []
        prev = None
        for frame in range(n):
            h, k, m, d, e, f = np.sin(phases[:6] + frame * np.array([.83, .71, .64, .91, .74, .69]))
            tx, ty = h * (6 if kind == 'lateral' else 3), k * (5 if kind == 'axial' else 2.3)
            theta = (.105 if kind == 'torsion' else .045) * m
            c, s = np.cos(theta), np.sin(theta)
            sx = 1 + .028 * d
            sy = 1 - (.092 if kind == 'compression' else .037) * d
            bend = (.0022 if kind == 'flexure' else .00085) * e
            u = (c * (x - tx) + s * (y - ty)) / sx
            v = (-s * (x - tx) + c * (y - ty)) / sy - bend * u * u
            if prev is not None:
                X, Y, C, S, A, B, D = prev
                px, py = A * u, B * (v + D * u * u)
                flows.append([x - X - C * px + S * py, y - Y - S * px - C * py])
            prev = tx, ty, c, s, sx, sy, bend
            U, V = (u - cx) / a, (v - cy) / b
            phi = np.arctan2(V, U)
            rad = 1 + .055 * np.cos(2 * phi + phases[6]) + .044 * np.sin(3 * phi + phases[7])
            rad += (.077 if kind == 'lobulated' else .019) * np.cos(5 * phi + phases[8])
            z = (rad - np.hypot(U, V)) * np.sqrt(a * b)
            q = .155 if kind == 'decorrelation' else .052
            amp = np.hypot(*(map_coordinates(t, [v + 72, u + 80], mode='reflect') +
                             q * field(1.2)[32:112, 32:128] for t in scatter))
            capsule = (.16 if kind == 'weak_capsule' else .33) * np.exp(-.5 * (z / .86) ** 2)
            ghost = (.43 if kind == 'double_echo' else .14) * expit(u / 5) * np.exp(-.5 * ((z + 4.6) / .92) ** 2)
            gain = (1 + (.21 if kind == 'gain' else .07) * f) * np.exp(-.0027 * y)
            gain *= 1 - (.54 if kind == 'shadow' else .16) * np.exp(-.5 * ((x - 12 * h) / 6) ** 2) * expit((y + 6) / 6)
            img = gain * ((.49 - .14 * expit(z)) * np.log1p(amp) + capsule + ghost)
            img = np.clip(img + r.normal(0, .009, x.shape), 0, 1)
            base = np.stack([np.ones_like(x), np.sin(u / 16), np.sin(v / 13), np.cos((u + v) / 14),
                np.sin((u - v) / 11), np.cos(u / 10 - v / 16), h + 0 * x, k + 0 * x, m * np.sin(x / 13),
                d * np.cos(y / 14), e * np.cos((x - y) / 19), np.sin(x / 16 + y / 11 + phases[9] + frame * .81)])
            common = z + np.einsum('c,chw->hw', coeff, base) + .055 * field(4)[32:112, 32:128]
            views = [common + .065 * field(3)[32:112, 32:128] for _ in range(2)]
            feat = np.einsum('ij,jhw->ihw', mix, base) + r.normal(0, .014, base.shape)
            rows.append((img, *views, feat, z))
        return tuple(np.array(col, dtype='f') for col in zip(*rows)) + (np.array(flows, dtype='f'),)
    return sweep(10), sweep(8)

def evaluate_case(cal, dep):
    img, t, r, f, z, truth = cal
    flow, soft = calibrate(img.copy(), t.copy(), r[:, :, ::-1].copy(), f.copy())
    flow = np.asarray(flow, dtype=np.float32)
    soft = np.asarray(soft, dtype=np.float32)
    dy, dx = np.gradient(flow, axis=(2, 3))
    det = (1 - dx[:, 0]) * (1 - dy[:, 1]) - dy[:, 0] * dx[:, 1]
    motion = float(np.linalg.norm(flow - truth, axis=1)[z[1:] >= -5].mean())
    supervision = float(np.abs(soft - expit(z))[np.abs(z) <= 3].mean())
    w = adapt(img, t, r, f, flow, soft)
    _, teacher, _, features, zd, true_flow = dep
    logits = deploy(torch.from_numpy(teacher), torch.from_numpy(features), w).numpy()
    p = expit(logits)
    mask, ref = logits > 0, zd > 0
    a, b = mask.sum((1, 2)), ref.sum((1, 2))
    overlap = (mask ^ ref).sum((1, 2)) / (a + b)
    prev = warp_image_with_flow(torch.from_numpy(p[:-1, None]), true_flow)[:, 0].numpy()
    band = np.abs(zd) <= 3
    flicker = float(np.abs(p[1:] - prev)[band[1:]].mean())
    tail_arr = np.sort(np.abs(p - expit(zd))[band])
    tail = float(tail_arr[int(np.ceil(.95 * (len(tail_arr) - 1)))])
    metrics = [motion, supervision, float(overlap.mean()), flicker, tail]
    bounds = [float(det.min()), float(det.max()), float(np.abs(a / b - 1).max()), float(overlap.max())]
    return metrics, bounds

def main():
    tag = sys.argv[1]
    add_seed = int(sys.argv[2])
    mult_seed = int(sys.argv[3])
    k = int(sys.argv[4])
    out_path = Path(sys.argv[5])
    t0 = time.time()
    records = []
    idx = 0
    for kind in names:
        for j in range(k):
            cal, dep = gen_case(add_seed, mult_seed, kind, j, idx)
            metrics, bounds = evaluate_case(cal, dep)
            records.append(dict(id=idx, family=kind, j=j, metrics=metrics,
                                det_min=bounds[0], det_max=bounds[1],
                                area=bounds[2], worst=bounds[3]))
            idx += 1
    dt = time.time() - t0
    out_path.write_text(json.dumps(dict(tag=tag, add_seed=add_seed, mult_seed=mult_seed,
                                        k=k, seconds=dt, records=records)))
    print(f"{tag} k={k} done in {dt:.1f}s")

if __name__ == '__main__':
    main()
