# Role A repair of the streaming EEG monitor

## What changed

The independent audit found that a joint bounded optimizer could meet every limit twice. The previous generator used small sensor noise and short dropouts. The new challenge retains the acquisition equations, frozen graph, pilot timing and oracle source. The contract now quantifies the ratio of each contact's noise scale to scalp RMS, the condition number after bridging, the fraction lost and the longest simultaneous outage. A design pilot used 24 subjects and exceeded the time target under load. The scored suite uses 12 subjects with six chronological windows each. Each subject undergoes two electronics calibrations.

The twelve regimes stress dense shunting, ocular contamination, motion, contact pops, full-cap loss, multiple simultaneous faults, high skew, larger bank losses, beta rebound, strong witness coupling, wide base gain dispersion and dense bridges with frequent pops. Every half-second has a bank loss and a complete interruption. A 6–8 sample blackout spans 23.4375–31.25 ms at 256 Hz. Poor and good contacts can change between windows. Analog voltages drive the detector even through saturation and telemetry loss. There is no additional clean calibration interval. The problem is synthetic bench metrology with no claim of patient safety.

## Live signal path

The pinned online covariance helper and the two convolutional transformer branches implement the preprocessing and inference path documented in PROVENANCE.md. The worker traces each covariance input, history and output and each graph stage. It checks parameters, buffers and module types before and after inference. The parent independently replays both the submitted aligned voltages and the clean phantom through a separate copy of the calibrated graph. It sends only the current packet to a fresh session worker and waits for the complete reply. Shared root access assumes compliance with the contract's ban on process and test interference.

The oracle fits graph conductance, channel skew, pickup, base gain and band-limited spatial coefficients. It differentiates the buffered gain through subsequent blocks, eliminates nuisance and edge variables and solves the projected normal equations iteratively. The source prior and grouped residual weights handle intervals with little reliable evidence. Delay and detector state persist between resets. The loaded symmetric whitening transform includes the current field and retains subject history across resets. Only alignment.py and decoder.py change.

## Evidence

The optimizer files in a-controls/strong_competent_baseline match b-controls/r1/strong byte for byte. The solver uses the full nonlinear forward model, a reverse derivative through the gain state, bounded L-BFGS-B with three Cauchy scales and cached calibration. Its unregularized fit is vulnerable to extended censoring and large differences between channel noise levels. The static control estimates a bridge and delay from the tones and uses fixed gain with robust projected reconstruction. The standalone control uses an independent tensor decoder. The untouched starter checks the public smoke input. Both structural controls fail before numerical scoring.

All timings below measure test.sh in fresh offline ARM64 Docker containers with two CPUs, a 3 GiB memory and swap-total limit, and no GPU. The memory monitor samples the combined RSS of the verifier, launcher and worker at 50 ms intervals. Sampling can miss short peaks and count shared pages twice. The cgroup peak provides a separate measurement.

With a new Python interpreter per subject, one oracle run took 124.72 seconds under contention and another took 134.45 seconds. Release verification preloads CPU numerical libraries in a separate launcher. It forks before loading any workspace code and waits for each child to exit successfully. Each subject still gets a fresh address space. The launcher sees no future packets and imports no candidate code. The resident memory sum includes the launcher and counts its shared pages again in the worker.

## Workload and calibration

The twelve-subject calibration pilot produced pooled temporal RMS of 0.03132 and absolute margin RMS of 0.06386. The second calibration set produced 0.03438 and 0.08019. Margin RMS varied by roughly a quarter even as field RMS moved by less than 1%. The final task uses four continuous axes. Whole-field and erased-field error isolate the cost of recovering missing samples, gain error measures the physical state, and electrode weight fidelity measures the downstream spatial response. Temporal states and both logits remain mandatory against frozen replay on every submitted aligned input. The hard confident sign check still compares against the clean input. Separate clean temporal and logit RMS ceilings were retired because a few high-sensitivity trials can dominate them.

The same equipment model and oracle ran on both suites. Development uses seed vector [97021, regime, 0]. After workload calibration, [8317259, regime, 0] generated independent subjects, electronics, faults and rhythms. The first held-out run passed all 418 checks. We subsequently tightened the limits using observed slack, including on the independent subjects. No limit was loosened. No subject was dropped or redrawn. The oracle did not change. Thus the second cohort was unseen by the solver and used in the final limit audit. The original limits and first receipts are retained under results/r2. Only results/release contains the release receipts.

All sessions have a common upper bound for each type of exposure. Larger witness excursions alter detector energy, so the high-pickup tier has a separate gain ceiling. Multiple simultaneous disturbances have a separate ceiling on each axis. The worst-session headroom on each axis uses the largest score divided by its applicable ceiling across the twelve subjects. Individual easier sessions can have more room. Each is still a mandatory check. All 52 inequalities and their individual headrooms are listed below.

The physics audit in severity.py separately checks nodal balance, delay carry, witness span, detector energy and gain recursion, signal support and the public workload bounds. Across 144 windows the measured bridge-mode condition number ranged from 1.849 to 2.953, missingness ranged from 18.98% to 23.81%, and longest complete outages ranged from six to eight samples. No window wraps the analog state. The executable bodies of EA_online and nine model classes match the pinned sources. The frozen graph also matches the public graph byte for byte.

The additional regularized control extends the independent optimizer with a quadratic source penalty, inverse-variance weighting, an additional continuation scale and a larger iteration cap. It is evaluated separately from the exact Role B control.

## Reproduction

Run from the private authoring directory on the ARM64 host with the local base installed.

```bash
id=$(basename "$PWD")
image=bmebench-a-$id:dev
task=$(realpath "../../tasks/$id")
docker build --network none -t "$image" "$task/environment"
bash benchmark.sh oracle1 oracle2 oracle-fresh1 oracle-fresh2 nop standalone_bypass decoupled_or_static strong_competent_baseline regularized
docker run --rm --network none --cpus 2 --memory 3g -v "$task/tests:/tests:ro" -v "$PWD/severity.py:/audit.py:ro" "$image" python3 /audit.py
python3 audit_r2.py
python3 verify_final.py
python3 report_r2.py
docker rmi -f "$image"
```

## Docker receipts
