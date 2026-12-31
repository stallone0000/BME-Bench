"""Wrong Control 3: decoupled/static/naive (fixed G - 0.5*(R+B), ignores strips/occlusions/Block inversion)."""
from pathlib import Path

STEM_EXT = '''
def calibrate(tokens):
    # Static G - 0.5*(R+B) on skin only; ignores FusionStem inversion, reference strips, drift, occlusions
    skin = tokens[:, 1:5, :, :]
    skin = skin - skin.mean(axis=0, keepdims=True)
    pulse = -1000.0 * (skin[..., 1] - 0.5 * (skin[..., 0] + skin[..., 2]))
    out = np.empty((720, 4, 4, 2), dtype=np.float64)
    out[..., 0] = np.clip(pulse, -80.0, 80.0)
    out[..., 1] = 0.8
    return out
'''

PRED_EXT = '''
from scipy.signal import butter, filtfilt

def predict(channels):
    sig = channels.mean(axis=1).astype(np.float64)
    b, a = butter(3, [0.7 / 15.0, 5.0 / 15.0], btype="band")
    w = filtfilt(b, a, sig)
    w = w - w.mean()
    std = w.std()
    w = w / std if std > 1e-8 else np.cos(2 * np.pi * 1.2 * np.arange(720) / 30.0)
    w = np.clip(w, -6.0, 6.0)
    # Global FFT peak rate
    spec = np.abs(np.fft.rfft(w * np.hanning(720), n=4096))
    freqs = np.fft.rfftfreq(4096, d=1.0 / 30.0)
    mask = (freqs >= 47.0 / 60.0) & (freqs <= 148.0 / 60.0)
    idx = np.argmax(spec[mask])
    hr = float(np.clip(freqs[mask][idx] * 60.0, 45.0, 150.0))
    out = np.empty((720, 2), dtype=np.float64)
    out[:, 0] = w
    out[:, 1] = hr
    return out
'''

def install(ws: Path, env_dir: Path) -> None:
    marker = "# --- editable extension ---\n"
    s_base = (env_dir / "stem.py").read_text().split(marker)[0] + marker
    p_base = (env_dir / "predictor.py").read_text().split(marker)[0] + marker
    (ws / "stem.py").write_text(s_base + 'import numpy as np\n' + STEM_EXT)
    (ws / "predictor.py").write_text(p_base + 'import numpy as np\n' + PRED_EXT)
