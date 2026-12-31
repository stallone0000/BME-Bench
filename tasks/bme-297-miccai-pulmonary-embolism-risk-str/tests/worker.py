import sys
import numpy as np
sys.path.insert(0, "/workspace")
from pipeline import solve

with open(sys.argv[1], "rb") as data, open(sys.argv[2], "wb") as out:
    for _ in range(int(sys.argv[3])):
        raw = {k: np.load(data, allow_pickle=False) for k in
               ("parent", "level", "radius", "hu", "spacing", "pool", "transit", "noise", "psf")}
        d, f = solve(raw)
        np.save(out, d, allow_pickle=False)
        np.save(out, f, allow_pickle=False)
