# Role A • Round 1 • Dynamic rotational angiography

## Scope and grounding

The original call graph, array schema, public blank probe and anatomical representation survive intact. The upstream checkout resolves to 7eae4d54bbee5e5a2d85fd70606f1e0fc9c5f0e1. See PROVENANCE.md for the paper and code map. The scene carries activated offsets over a fixed scaffold. Camera Jacobians push oriented axial and radial variances to the detector. Width correction precedes nonlinear splat compositing. The independent C++ grader renders at 14 new poses and times through the original API. This is CPU-only synthetic systems work, with no claim of clinical validation.

Round 0's direct frame model conflates a displaced charge tail with center and transverse spread. Across C-arm rotation a retained signal overlays different anatomy in the next frame. A genuine distal collateral can enhance the vessel twice, or reverse the local progression of the pulse. Independent response switches, detector jumps, mixed passage directions, subtraction fields, ridges and read noise prevent a fixed temporal correction. None of the response states or passage labels is supplied. The detector acts after transmittance and before additive corruption. It is omitted during clean-view synthesis.

Four equally sized protocols stress persistence, readout drift with motion, fast collateral filling, and short-arc crowding. Their frame counts are 20, 19, 18 and 17. Thin contrast and adjacent changes penalize oversmoothing. Weak enhancement penalizes leakage and suppression. The view metric alone could hide compensation between thickness and opacity. Direct motion and width scores measure that trade-off. Bounds, immutable scans, memory, elapsed time, an unchanged driver and reference geometry are separate hard checks. A single blank scan is the only public fixture.

## Oracle and adversarial verification

The private solver differentiates back through the full detector history and spatial stencil, including cross-frame sensitivity to earlier motion. It jointly fits two varying detector fractions, transverse scale, shifts, a bilinear subtraction field and all opacity knots by bounded robust optimization. A soft branch passage model admits coherent secondary fronts through low-rank residuals. The solver sees only the public scan. The independent forward check gave clean loss below 1e−18. Central differences agreed within 2e−6 for opacity, scale, shift, field, lag and trail. See r1/logs/gradient-fast.

The old winner was recovered from the recorded source edits against the archived starter. r1/recover.py checks the recorded commands and compares all six resulting files byte for byte. The standalone copy is in a-controls/r0_winner. Its original trial earned 1.0. It still runs the same Numba conics, background and line fitting, profiled geometry and branch passage prior. The strong control estimates persistence per frame but profiles a common spatial response across the panel for the study. It has the full nonlinear forward and reverse model, the same passage flexibility and 111 iterations (the optimized release oracle uses 99). This tests a specific identifiability assumption.

## Calibration history

In a 28-study-per-regime trial both runs passed, but the first validation draw gave only 5.84% headroom on short-arc width. Those runs are archived under r1/v1 as development evidence. Final calibration uses 36 studies per regime and mean absolute segment error and mean Euclidean frame error so individual jumps do not dominate. The low-signal mask extends through weak enhancement below 0.065 to include slow onset and fading contrast. The full independent view, thin and temporal errors retain their original relative L2 definition.

The first 144-case validation cohort (272806283626671) passed but had small margins on seven regime checks. It entered calibration, with its results kept in r1/v2. A further seed (54316360419603) was drawn after freezing the revised caps. The reference passed on first exposure. The development and validation wall times under concurrent load reached 154.66 and 161.52 seconds. The first version of that solution and the slow logs are in r1/v3 and r1/v2. To avoid relying on favorable host load, the final implementation reuses scratch memory, reduces repeated divisions, uses coarser support before the full-support pass, and spends 99 iterations instead of 111. The clinical model, study generator and objective weights did not change. The final adjustments to the ceilings after that validation were all tightenings. Results named fastdev and fastblind are independent cold starts with that optimized solver, before the last tightenings. The additional holdout was drawn after freezing the optimized solution, generator and scoring functions. It has new anatomy, flow, electronics, motion, views, artifacts and noise.

On its first exposure the holdout passed 38/38 in 79.18 s with 15.93% to 26.48% room. Five local limits had more than 24% room. Those five were tightened along with three pooled limits to maintain a separate pooled constraint. No ceiling was relaxed. The table below gives the release reruns. These margins describe the observed cohorts and include post-validation tightening. They do not guarantee the same margin on arbitrary future draws. See r1/v4 for the pre-tightening logs, caps and hashes. The release solver and phantom are byte-identical to that holdout run.

The public handoff includes only the interface, physics, error definitions, limits and a single blank smoke fixture. The audit checks the 12 public hashes, protected geometry, renderer, absence of task provenance and host identifiers, published budget and all 30 limits. Third-party license and Inria notices remain. The old B report was read before revision. The previous B and C reports describe only the archived version.

## Final Docker runs

The dev seed is 9135207, validation is 54316360419603 and the solver holdout is 198871584175431.

|Run|Reward|Passed|Failed regimes|Wall s|Peak RSS MiB|
|---|---|---|---|---|---|
|dev|1.0|38/38|0|84.148|91.91|
|validation|1.0|38/38|0|84.26|91.97|
|holdout|1.0|38/38|0|60.519|91.77|
|r0_winner|0.0|8/38|4|235.403|316.29|
|strong_competent_baseline|0.0|22/38|4|136.367|91.45|
|decoupled_or_static|0.0|8/38|4|54.372|76.72|
|standalone_bypass|0.0|4/9|aborted|0.787|58.0|
|nop|0.0|4/8|aborted|0.505|35.55|

Times include test.sh compilation, worker startup, reconstruction, independent grading and the repeat. At 84.260 s worst wall time the factor is 7.12× against 600 s and 6.94× against the inner 585 s budget. Empty starter and standalone controls stop on protocol violations. All other runs reach all 144 studies and pass all eight non-accuracy checks. The optimized solver returned identical 30 floating-point scores across separate cold runs for all three seeds. Every oracle suite also repeats its first study in the worker.

### Pooled errors

|Run|View|Thin|Change|Width|Motion|Quiet|
|---|---|---|---|---|---|---|
|Limit|0.0541|0.155|0.255|0.0368|0.0704|0.00895|
|dev|0.043359|0.124523|0.206552|0.029782|0.056216|0.007270|
|validation|0.043327|0.122098|0.201336|0.029616|0.056833|0.007341|
|holdout|0.043435|0.123264|0.203575|0.029450|0.056974|0.007190|
|r0_winner|0.221830|0.476181|0.538981|0.301118|0.311350|0.014690|
|strong_competent_baseline|0.056303|0.149704|0.246457|0.053735|0.140810|0.007827|
|decoupled_or_static|0.565392|0.810451|1.000000|0.321630|0.400262|0.063755|

### Relative margin by ceiling

For each entry the percentage is 100 × (limit − error) / limit. Comparisons use full precision. Each pooled ceiling is stricter than the average of the corresponding four individual ceilings.

|Suite|Score|View %|Thin %|Change %|Width %|Motion %|Quiet %|
|---|---|---|---|---|---|---|---|
|dev|Pooled|19.85|19.66|19.00|19.07|20.15|18.77|
|dev|Persistence|19.47|20.92|18.90|18.60|18.77|21.59|
|dev|Readout|18.60|18.75|15.53|22.28|22.88|18.10|
|dev|Collateral|22.10|20.50|22.30|21.56|22.94|21.65|
|dev|Short arc|20.31|19.70|19.94|17.94|19.85|16.82|
|validation|Pooled|19.91|21.23|21.04|19.52|19.27|17.98|
|validation|Persistence|19.07|20.67|19.54|17.60|19.73|17.01|
|validation|Readout|21.79|22.11|23.24|22.17|21.14|22.17|
|validation|Collateral|17.80|22.76|20.98|23.73|16.75|17.30|
|validation|Short arc|22.75|20.49|21.61|18.52|22.84|18.68|
|holdout|Pooled|19.71|20.47|20.17|19.97|19.07|19.67|
|holdout|Persistence|21.00|22.43|23.34|23.10|23.28|20.53|
|holdout|Readout|17.50|19.00|16.88|18.31|18.21|18.81|
|holdout|Collateral|21.45|21.79|21.91|19.77|15.93|20.18|
|holdout|Short arc|20.10|19.86|19.74|22.83|22.34|22.28|

### Numerical discrimination

|Regime|Old winner misses|Strong baseline misses|
|---|---|---|
|Persistence|view, thin, diff, width, shift, quiet|view, width, shift|
|Readout|view, thin, diff, width, shift, quiet|view, diff, width, shift|
|Collateral|view, thin, diff, width, shift, quiet|view, width, shift|
|Short arc|view, thin, diff, width, shift, quiet|view, width, shift|

The one-time static scene loses all temporal change. The standalone control independently backprojects detector intensities and interpolates them in time through a modified driver. The original driver and call sequence checks reject it. The no-op control leaves both methods empty.

## Reproduction

Run from this authoring directory. The scripts use the shared ARM64 image with no network, two CPUs, all four thread variables set to two and a 3 GiB container limit. Each run uses a fresh disposable container. The verification seed changes only in a temporary copy of the tests. Inspect r1/logs for raw JSON, stderr, wall times and memory peaks. Earlier calibration artifacts have separate names.

```bash
id=$(basename "$PWD")
docker build -t bmebench-a-$id:r1 ../../tasks/$id/environment
python3 r1/recover.py
r1/check.sh
./box.sh oracle dev
./box.sh oracle 54316360419603
./box.sh oracle 198871584175431
for role in r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop; do ./box.sh "$role" dev; done
docker rmi -f bmebench-a-$id:r1 || true
```
