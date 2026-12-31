"""Control 2b: Standalone encoder-only bypass (ignores optical pixels)."""
from pathlib import Path

EXT = r'''
def reconstruct(pixels, enc, f, baseline, sigma):
    T = pixels.shape[0]
    x = np.asarray(enc[3:3+T], dtype=np.float64).copy()
    x[:, 0] = np.clip(x[:, 0], -40.0, 40.0)
    x[:, 1] = np.clip(x[:, 1], -40.0, 40.0)
    x[:, 2] = np.clip(x[:, 2], 50.0, 125.0)
    rn = np.linalg.norm(x[:, 3:6], axis=1, keepdims=True)
    x[:, 3:6] *= np.minimum(1.0, 2.5 / np.maximum(rn, 1e-12))
    x[:, 6] = np.clip(x[:, 6], -1.2, 1.2)
    x[:, 7:9] = np.clip(x[:, 7:9], 0.0, 0.8)
    return x
'''

def install(target="/workspace/action_utils.py"):
    p = Path(target)
    marker = "# === TRACKING EXTENSION ===\n"
    head = p.read_text(encoding="utf-8").split(marker, 1)[0] + marker
    p.write_text(head + EXT, encoding="utf-8")

if __name__ == "__main__":
    install()
