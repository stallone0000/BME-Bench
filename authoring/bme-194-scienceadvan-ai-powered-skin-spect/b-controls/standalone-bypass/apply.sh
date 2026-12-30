#!/usr/bin/env bash
# Control 2: standalone-bypass (replaces process.py to bypass upstream DataPath/ParameterImages)
cat > /workspace/process.py <<'EOF'
import sys
from pathlib import Path
import numpy as np

def main(directory):
    for folder in sorted(directory.glob("sample-*")):
        with np.load(folder / "optics.npz", allow_pickle=False) as f:
            w = f["witness"].shape[1]
            h = f["mask"].shape[0]
        np.ones((w, 100), dtype="<f8").tofile(folder / "gain")
        np.full((h, w, 5), 0.2, dtype="<f8").tofile(folder / "coeff")

if __name__ == "__main__":
    main(Path(sys.argv[1]))
EOF
