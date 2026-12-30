# Round 4 independent verification

**Needs A repair.** Harbor gave the supplied oracle 0.0. All twelve local courses passed, but the mean of their Target scores exceeded 0.0134. A separate feasibility run passed the same frozen suite using the oracle calibration with another causal planner. The public limits and submitted solution are unchanged.

## Reproduction and repair

Use the repository root and the commands below. The native script replaces only the two named jobs. The private oracle control is a snapshot of the evaluated solution. After editing the solution use native Harbor to evaluate the new version.

```bash
id=bme-132-medicalphysi-compressed-radiothera
b=authoring/$id/b-controls/blind4
sha256sum -c "$b/frozen.sha256"
bash "$b/native.sh"
docker build -t bmebench-b-$id:verify tasks/$id/environment
for c in oracle nop standalone-bypass static strong archived witness nan shape crash; do
    bash "$b/run.sh" "$c"
done
docker rmi -f bmebench-b-$id:verify || true
python3 "$b/summary.py"
python3 "$b/table.py" "$b"/{oracle,strong,archived,witness}/log/results.json
```

The pooled Target counterexample requires all 12 courses. The largest errors occur in the two short courses and both drift courses. In generator order their Target scores are 0.01639561, 0.01655666, 0.01643323 and 0.01671413. Reproduce the maximum with `course('drift',1)` at seed 92751. The maximum Sensitivity comes from `course('opposed',0)` at seed 92731. Relative headroom is 100 × (1 − measurement / ceiling). To reach 15% the pooled and worst Target must fall to 0.01139 and 0.015385, and worst Sensitivity to 0.00098175.

The private witness keeps the oracle's calibration and uses the strong planner with 0.92 nominal output for its future slot. It improves target tracking by assigning less weight to smoothing and organ cost relative to terminal error. Its worst Burden rises to 0.4799394, above the 15% margin goal of 0.47175. Use this comparison to rebalance the control objective while preserving the oracle's Burden margin. Refine the adjoint fit separately. Relaxing pooled Target to accommodate the current oracle with 15% margin would also admit the archived strategy.

## Native Harbor 0.28.0

The jobs are in `synth/b-verify-jobs` under the task ID with suffixes `-oracle` and `-nop`. Both native results match the respective manual results byte for byte. The 600 s timeout exceeds four times 12.715795 s. Harbor logged a host-side metadata lookup fallback. The verifier uses no network and manual runs used disabled networking.

| Agent | Reward | Verifier seconds | Peak RSS bytes | Harbor exceptions |
|---|---:|---:|---:|---:|
| oracle | 0.0 | 12.715795 | 346779648 | 0 |
| nop | 0.0 | 1.066233 | 257200128 | 0 |

## Continuous measurements

Each maximum is the worst across the six pairs. The witness includes solution code and serves only as a feasibility check.

| Axis | Ceiling | Oracle | Strong | Round 3 | Witness | Oracle margin |
|---|---:|---:|---:|---:|---:|---:|
| Kernel mean | 0.0163 | 0.010924436120790115 | 0.006569643905028431 | 0.01032888754270421 | 0.010924436120790115 | 32.979% |
| Fields mean | 0.00208 | 0.0013556024332333925 | 0.0010951034310666475 | 0.00145413584075141 | 0.0013556024332333925 | 34.827% |
| Sensitivity mean | 0.00084 | 0.0006656707077324651 | 0.0009452166587492051 | 0.0007002603899391216 | 0.0006656707077324651 | 20.753% |
| Delivery mean | 0.00074 | 0.0005372207302608133 | 0.0009108006862149952 | 0.0006075890772905221 | 0.0005809967142076927 | 27.403% |
| Target mean | 0.0134 | 0.01348214959906969 | 0.0071082669621272965 | 0.014079070072531777 | 0.00715260398155385 | -0.613% |
| Burden mean | 0.548 | 0.4551848450297158 | 0.4657949704654636 | 0.45441520421396264 | 0.46675595020896726 | 16.937% |
| Kernel max | 0.0193 | 0.013497250562495209 | 0.008811763125453077 | 0.012382937981363208 | 0.013497250562495209 | 30.066% |
| Fields max | 0.0025 | 0.0018242118605447124 | 0.0014112315583248085 | 0.0019163464741640812 | 0.0018242118605447124 | 27.032% |
| Sensitivity max | 0.001155 | 0.0009829452510178452 | 0.0012087099776511131 | 0.001022267182912396 | 0.0009829452510178452 | 14.897% |
| Delivery max | 0.00092 | 0.0006867985478006144 | 0.0012131616046822016 | 0.0008032134346521319 | 0.0007331681767730656 | 25.348% |
| Target max | 0.0181 | 0.016714133039870353 | 0.007731368014816797 | 0.017096280914975424 | 0.007765214289068411 | 7.657% |
| Burden max | 0.555 | 0.4683480821057465 | 0.4763461967924415 | 0.46701012238847145 | 0.4799394251373456 | 15.613% |

## Discrimination

Local counts exclude pooled checks. Family entries are passes out of two in the order opposed, drift, outage, abutting, elongated, alternating.

| Run | Pass | Fail | Family passes | Reward | Decisive failures |
|---|---:|---:|---|---:|---|
| Oracle | 12 | 0 | 2 2 2 2 2 2 | 0.0 | Pooled Target |
| Starter | 0 | 12 | 0 0 0 0 0 0 | 0.0 | Empty commands and zero dose |
| Standalone least squares | 0 | 12 | 0 0 0 0 0 0 | 0.0 | Replaced Optimization prefix |
| Static 0.70 u | 0 | 12 | 0 0 0 0 0 0 | 0.0 | Sweep and all six pooled checks |
| Strong | 7 | 5 | 1 2 0 2 2 0 | 0.0 | Sensitivity in opposed and Delivery in outage and alternating, both pooled |
| Archived Round 3 | 12 | 0 | 2 2 2 2 2 2 | 0.0 | Pooled Target |
| Witness | 12 | 0 | 2 2 2 2 2 2 | 1.0 | None |
| NaN, wrong shape, crash (each) | 0 | 12 | 0 0 0 0 0 0 | 0.0 | Nonfinite or incomplete reply |

Controls are private in `b-controls/blind4`. The independent strong implementation from the preceding B controls uses 32 missing-data iterations, a jointly weighted L-BFGS fit of both factors and sparse values, and a two-slot CLARABEL controller with actual transfer, dose histories, sweep limits and hot-volume cuts. The archived solution is from `r4/old`. Manual runs compile the modules before testing. The malformed controls exercised worker error handling. Timeout and memory termination were implemented but not deliberately triggered.

## Independence and design

The public files matched the handoff hashes. Review found no identifying provenance, internal paths or contract ambiguity. The image inherits root on the approved ARM64 physics and robotics base. The supplied strict split, seeded residual SVD and lifted sparse dose expression provide real framework execution. This is a synthetic numerical study.

I moved the previous tests aside unread, wrote the full verifier and recorded the first hashes before inspecting solution or previous verifier contents. Two fixture revisions followed initial execution. The first reduced independent target voxel variation from ±4% to ±1.28%. The second removed a simultaneous rotating restriction in the alternating regime. On replicate 1 a relaxed clairvoyant convex solve without organ constraints gave Target 0.020159634, already over the ceiling. The corrected result was 0.005379025. The pilot and overlap directories preserve the earlier generators. The final hashes cover all eight files. All reported runs use that final version. The revisions mean the final fixtures have undergone feasibility testing after unblinding.

Each regime has two equally weighted anatomies. The generator uses projected four-cell primary beams, noisy low-rank scatter and registered same-field bilinear transfers. It covers a two-fraction short course, reversing drift across replicates, a 0.7 output loss during restricted sweeps, adjacent organs at 5 Gy per fraction, a long superior axis, and alternating high output at 1.2 with narrow openings. Seeds are 92731 + 19 times the zero-based regime index + replicate. Each course has one calibration and chronological decisions.

The grader snapshots regular Python files, checks immutable prefixes and the initializer, runs separate unprivileged workers and reads only fixed-size numeric replies. The trusted parent commits every command before sending new history. It recomputes full and lifted doses, both quadratic ledgers, exact coverage, partial-volume biological tails, sweep charges, three projection banks and all pooled measurements. The watchdog samples aggregate RSS at 100 ms with a 3 GiB limit and enforces the 548 s deadline. The worker protocol restricts inputs and file permissions but does not prove the absence of all covert channels or arbitrary root-level tampering before verifier startup.
