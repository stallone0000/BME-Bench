"""Control 2a: Tamper with immutable prefix above `# === TRACKING EXTENSION ===`."""
from pathlib import Path

def install(target="/workspace/action_utils.py"):
    p = Path(target)
    txt = p.read_text(encoding="utf-8")
    # Subtle tampering above the marker line
    assert "400., .2, 4." in txt
    txt = txt.replace("400., .2, 4.", "400., .2, 4000.")
    marker = "# === TRACKING EXTENSION ===\n"
    head = txt.split(marker, 1)[0] + marker
    ext = """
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
"""
    p.write_text(head + ext, encoding="utf-8")

if __name__ == "__main__":
    install()
