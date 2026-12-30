"""Paired physical perturbations. Regenerate exposures with the same nuisance draw."""
import sys
import numpy as np

sys.path[:0] = ["/tests", "/workspace"]
import inference
import synth_regimes as gen

for regime in (5, 9):
    for study in (1, 2, 3):
        c, truth = gen.generate_study(regime, study)
        # Move the contrast layer abruptly at peak signal, preserving anatomy.
        shift = truth["shift"].copy()
        start = np.argmax(np.sum(truth["V"] ** 2, axis=(1, 2)))
        window = slice(start, start+2)
        shift[window] += [1.4, -1.3]
        assert np.max(abs(shift)) <= 6
        q = truth["q"].copy()
        _, density, _ = gen.ref_ops.render(c, q, truth["warp"], shift)
        c["cine"] = np.clip(c["cine"] + 0.5 * (truth["V"] - density), 0, 255)
        result = inference.predict_sequence(c)
        err = np.linalg.norm(result[2][window] - shift[window], axis=1)
        print(truth["study_id"], start, "peak-window shift error", err)
        assert err.max() < 0.3
