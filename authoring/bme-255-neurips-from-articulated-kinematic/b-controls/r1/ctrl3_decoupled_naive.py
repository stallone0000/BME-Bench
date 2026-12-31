"""Control 3: Decoupled naive optical + raw encoder fusion (no lag/coupling/delay/swap/jump model)."""
from pathlib import Path

EXT = r'''
def _clip_state(x):
    x = np.asarray(x, dtype=np.float64).copy()
    x[:, 0] = np.clip(x[:, 0], -40.0, 40.0)
    x[:, 1] = np.clip(x[:, 1], -40.0, 40.0)
    x[:, 2] = np.clip(x[:, 2], 50.0, 125.0)
    rn = np.linalg.norm(x[:, 3:6], axis=1, keepdims=True)
    x[:, 3:6] *= np.minimum(1.0, 2.499999 / np.maximum(rn, 1e-12))
    x[:, 6] = np.clip(x[:, 6], -1.2, 1.2)
    x[:, 7:9] = np.clip(x[:, 7:9], 0.0, 0.8)
    return x

def reconstruct(pixels, enc, f, baseline, sigma):
    from scipy.ndimage import uniform_filter1d
    T = pixels.shape[0]
    e = _clip_state(enc[3:3+T])
    # Naive per-frame stereo triangulation of marker 1 (wrist origin) + marker 2
    uL = pixels[:, 0, :, 0]
    vL = pixels[:, 0, :, 1]
    uR = pixels[:, 1, :, 0]
    disp = uL - uR
    valid = np.isfinite(disp) & (disp > 10.0) & (disp < 200.0) & np.isfinite(vL)
    Z = np.where(valid, f * baseline / np.where(valid, disp, 1.0), np.nan)
    X = np.where(valid, (uL - 320.0) * Z / f, np.nan)
    Y = np.where(valid, (vL - 240.0) * Z / f, np.nan)

    # Use median offset between wrist marker 1 optical and encoder
    x = e.copy()
    vis1 = np.isfinite(Z[:, 1]) & (Z[:, 1] >= 50.0) & (Z[:, 1] <= 125.0)
    if np.any(vis1):
        ox = np.median(X[vis1, 1] - e[vis1, 0])
        oy = np.median(Y[vis1, 1] - e[vis1, 1])
        oz = np.median(Z[vis1, 1] - e[vis1, 2])
        x[:, 0] += ox
        x[:, 1] += oy
        x[:, 2] += oz
        # Blend lightly toward optical wrist where available
        x[vis1, 0] = 0.6 * x[vis1, 0] + 0.4 * X[vis1, 1]
        x[vis1, 1] = 0.6 * x[vis1, 1] + 0.4 * Y[vis1, 1]
        x[vis1, 2] = 0.6 * x[vis1, 2] + 0.4 * Z[vis1, 1]

    if T >= 5:
        x = uniform_filter1d(x, size=3, axis=0, mode="nearest")
    return _clip_state(x)
'''

def install(target="/workspace/action_utils.py"):
    p = Path(target)
    marker = "# === TRACKING EXTENSION ===\n"
    head = p.read_text(encoding="utf-8").split(marker, 1)[0] + marker
    p.write_text(head + EXT, encoding="utf-8")

if __name__ == "__main__":
    install()
