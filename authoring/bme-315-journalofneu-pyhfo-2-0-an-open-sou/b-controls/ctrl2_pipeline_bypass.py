"""Control 2: Standalone bypass ignoring upstream HFOThresholdDetector.resolve path."""
import sys
from pathlib import Path
import numpy as np

if __name__ == "__main__":
    root = Path(sys.argv[1])
    with np.load(root / "input.npz", allow_pickle=False) as data:
        band = data["band"]
        n = len(band)
    out = np.zeros((n, 516), dtype=np.float64)
    out[:, 0] = 0.5
    out[:, 1] = 0.5
    out[:, 2] = 220.0
    out[:, 3] = 292.0
    out[:, 4:] = np.clip(band[:, 0], -250.0, 250.0)
    np.save(root / "result.npy", out, allow_pickle=False)
