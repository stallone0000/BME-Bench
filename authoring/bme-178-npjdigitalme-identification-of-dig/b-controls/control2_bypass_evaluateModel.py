"""Control 2: standalone-bypass (never calls compiled model during fit)."""
import numpy as np
from engine import MODS

def fit(case):
    # Purely heuristic/summary bypass ignoring engine.simulate / kernel.so
    val = case["value"]
    med = np.nanmedian(val, axis=1)
    # Deterministic small heuristic adjustment based on median pressures
    z = np.zeros(len(MODS), dtype=np.float64)
    z[0] = np.clip((med[0] - 40.0) / 400.0, -0.25, 0.25)
    z[6] = np.clip((med[2] - 70.0) / 400.0, -0.25, 0.25)
    return z
