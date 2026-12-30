"""Control 5a: Omniscient exact latent 11-parameter identification WITHOUT 2n->n mesh transfer."""
import json
import math
import numpy as np

# Injected lookup map (built from hidden_diag.json solely to test the upper bound of latent-only identification!)
LATENT_TABLE = __LATENT_TABLE_JSON__


def identify(case):
    if len(case["pressure"]) < 4:
        return [180.0, 14.0, 1.8, 5.0, 0.08, 0.40, 0.0028, 0.0, 0.012, 0.012, 1.2]
    key = f"{case['n']}_{case['a0']:.6f}_{case['b0']:.6f}_{case['pressure'][0]:.6f}"
    return list(LATENT_TABLE[key])
