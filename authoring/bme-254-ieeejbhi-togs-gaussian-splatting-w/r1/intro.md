# Role A • Round 1 • Dynamic rotational angiography

## Scope and grounding

The original call graph, array schema, public blank probe and anatomical representation survive intact. The upstream checkout resolves to 7eae4d54bbee5e5a2d85fd70606f1e0fc9c5f0e1. See PROVENANCE.md for the paper and code map. The scene carries activated offsets over a fixed scaffold. Camera Jacobians push oriented axial and radial variances to the detector. Width correction precedes nonlinear splat compositing. The independent C++ grader renders at 14 new poses and times through the original API. This is CPU-only synthetic systems work, with no claim of clinical validation.

Round 0's direct frame model conflates a displaced charge tail with center and transverse spread. Across C-arm rotation a retained signal overlays different anatomy in the next frame. A genuine distal collateral can enhance the vessel twice, or reverse the local progression of the pulse. Independent response switches, detector jumps, mixed passage directions, subtraction fields, ridges and read noise prevent a fixed temporal correction. None of the response states or passage labels is supplied. The detector acts after transmittance and before additive corruption. It is omitted during clean-view synthesis.

Four equally sized protocols stress persistence, readout drift with motion, fast collateral filling, and short-arc crowding. Their frame counts are 20, 19, 18 and 17. Thin contrast and adjacent changes penalize oversmoothing. Weak enhancement penalizes leakage and suppression. The view metric alone could hide compensation between thickness and opacity. Direct motion and width scores measure that trade-off. Bounds, immutable scans, memory, elapsed time, an unchanged driver and reference geometry are separate hard checks. A single blank scan is the only public fixture.

## Oracle and adversarial verification

The private solver differentiates back through the full detector history and spatial stencil, including cross-frame sensitivity to earlier motion. It jointly fits two varying detector fractions, transverse scale, shifts, a bilinear subtraction field and all opacity knots by bounded robust optimization. A soft branch passage model admits coherent secondary fronts through low-rank residuals. The solver sees only the public scan. The independent forward check gave clean loss below 1e−18. Central differences agreed within 2e−6 for opacity, scale, shift, field, lag and trail. See r1/logs/gradient.

The old winner was recovered from the recorded source edits against the archived starter. r1/recover.py checks the recorded commands and compares all six resulting files byte for byte. The standalone copy is in a-controls/r0_winner. Its original trial earned 1.0. It still runs the same Numba conics, background and line fitting, profiled geometry and branch passage prior. The strong control estimates persistence per frame but profiles a common spatial response across the panel for the study. It has the full nonlinear forward and reverse model, the same passage flexibility and the same iteration budget as the oracle. This tests a specific identifiability assumption.

## Calibration history

In a 28-study-per-regime trial both runs passed, but the first validation draw gave only 5.84% headroom on short-arc width. Those runs are archived under r1/v1 as development evidence. Final calibration uses 36 studies per regime and mean absolute segment error and mean Euclidean frame error so individual jumps do not dominate. The low-signal mask extends through weak enhancement below 0.065 to include slow onset and fading contrast. The full independent view, thin and temporal errors retain their original relative L2 definition.
