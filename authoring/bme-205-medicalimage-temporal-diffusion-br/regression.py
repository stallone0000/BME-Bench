"""Blind counterexamples. Diagnostic limits here are private regression assertions."""
import sys
import numpy as np

sys.path[:0] = ["/tests", "/workspace"]
import run_verifier as ev
import inference

for regime, frames in [(5, slice(2, 4)), (9, slice(15, 24))]:
    case, truth = ev.synth_regimes.generate_study(regime, 1)
    out = inference.predict_sequence(case)
    result, message = ev._validate_prediction(case, out)
    assert result is not None, message
    metrics = ev._compute_metrics(case, *result[3:], truth)
    delta = np.linalg.norm(result[2] - truth["shift"], axis=1)
    print(truth["study_id"], "peak shift error in affected window", delta[frames].max())
    print("arrival, beta, gain", result[0][-3:], "vs", truth["q"][-3:])
    print(metrics)
    assert delta[frames].max() < 0.6
    assert metrics["temporal_change"] < 0.065 and metrics["vessel_density"] < 0.026
    assert np.max(np.abs(result[0][-3:] - truth["q"][-3:]) / [0.01, 0.005, 0.5]) < 1
