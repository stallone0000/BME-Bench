"""Control 3: Decoupled naive stereo triangulation + static encoder offset fusion."""
def patch_workspace(src_action_utils: str, dst_action_utils: str):
    with open(src_action_utils, "r", encoding="utf-8") as fh:
        txt = fh.read()
    addition = '''
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

def _clamp_state(x):
    x = np.array(x, dtype=np.float64, copy=True)
    x[:, 0] = np.clip(x[:, 0], -40.0, 40.0)
    x[:, 1] = np.clip(x[:, 1], -40.0, 40.0)
    x[:, 2] = np.clip(x[:, 2], 50.0, 125.0)
    rn = np.linalg.norm(x[:, 3:6], axis=1, keepdims=True)
    x[:, 3:6] *= np.minimum(1.0, 2.5 / np.maximum(rn, 1e-12))
    x[:, 6] = np.clip(x[:, 6], -1.2, 1.2)
    x[:, 7:9] = np.clip(x[:, 7:9], 0.0, 0.8)
    return x

def reconstruct(pixels, enc, f, baseline, sigma):
    T = pixels.shape[0]
    enc_c = np.array(enc[3:3+T], dtype=np.float64, copy=True)
    # Per-frame stereo triangulation for wrist markers 1,2,5,6,7,8 -> simple position estimate
    opt_pos = np.full((T, 3), np.nan, dtype=np.float64)
    for t in range(T):
        ul, vl = pixels[t, 0, :, 0], pixels[t, 0, :, 1]
        ur, vr = pixels[t, 1, :, 0], pixels[t, 1, :, 1]
        disp = ul - ur
        ok = np.isfinite(ul) & np.isfinite(vl) & np.isfinite(ur) & np.isfinite(vr) & (disp > 10.0) & (disp < 120.0)
        if ok[1]:
            z = f * baseline / disp[1]
            x = (ul[1] - 320.0) * z / f
            y = (vl[1] - 240.0) * z / f
            opt_pos[t] = [x, y, z]
        elif np.any(ok[[2, 5, 6, 7, 8]]):
            idx = np.where(ok)[0]
            z = f * baseline / disp[idx]
            x = (ul[idx] - 320.0) * z / f
            y = (vl[idx] - 240.0) * z / f
            opt_pos[t] = np.median(np.stack([x, y, z], axis=-1), axis=0)

    # Constant median offset between optical wrist pos and encoder
    valid = np.all(np.isfinite(opt_pos), axis=1)
    out = enc_c.copy()
    if np.any(valid):
        off = np.median(opt_pos[valid] - enc_c[valid, :3], axis=0)
        out[:, :3] = enc_c[:, :3] + off[None, :]
        # Blend with raw optical where valid
        out[valid, :3] = 0.5 * out[valid, :3] + 0.5 * opt_pos[valid]
    if T >= 7:
        w = min(7, T if T % 2 == 1 else T - 1)
        out = savgol_filter(out, w, 2, axis=0)
    return np.ascontiguousarray(_clamp_state(out), dtype=np.float64)
'''
    marker = "# === TRACKING EXTENSION ===\n"
    idx = txt.index(marker) + len(marker)
    with open(dst_action_utils, "w", encoding="utf-8") as fh:
        fh.write(txt[:idx] + addition)

if __name__ == "__main__":
    import sys
    patch_workspace(sys.argv[1], sys.argv[2])
