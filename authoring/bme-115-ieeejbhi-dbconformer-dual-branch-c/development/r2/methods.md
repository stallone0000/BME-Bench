## Workload and calibration

The first repair pilot produced pooled temporal RMS of 0.03132 and absolute margin RMS of 0.06386. The second calibration set produced 0.03438 and 0.08019. Margin RMS varied by roughly a quarter even as field RMS moved by less than 1%. The final task uses four continuous axes. Whole-field and erased-field error isolate the cost of recovering missing samples, gain error measures the physical state, and electrode weight fidelity measures the downstream spatial response. Temporal states and both logits remain mandatory against frozen replay on every submitted aligned input. The hard confident sign check still compares against the clean input. Separate clean temporal and logit RMS ceilings were retired because a few high-sensitivity trials can dominate them.

The same equipment model and oracle ran on both suites. Development uses seed vector [97021, regime, 0]. After workload calibration, [8317259, regime, 0] generated independent subjects, electronics, faults and rhythms. The first held-out run passed all 418 checks. We subsequently tightened the limits using observed slack, including on the independent subjects. No limit was loosened. No subject was dropped or redrawn. The oracle did not change. Thus the second cohort was unseen by the solver and used in the final limit audit. The original limits and first receipts are retained under results/r2. Only results/final contains the release receipts.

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
