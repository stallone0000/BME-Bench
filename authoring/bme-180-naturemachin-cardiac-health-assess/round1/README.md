# Round 1 verification files

The parent A-REPORT.md is the summary. The authoritative final inputs are in `frozen/`. The deployment copy in tasks initially has identical content. Role B may replace its tests during independent verification.

- `locked.sha256`, `locked.time` and `public.sha256` identify the final surface.
- `confirmation/` differs from `frozen/tests/` only in SEED. The complete final outputs are development-1.log, development-2.log, confirmation-1.log, confirmation-2.log and the six logs named for their controls.
- `python3 -B results.py` checks the frozen contract against the logged ceilings, replays the report assertions and writes metrics.csv. Each row has per-seed errors, percentage margins and control scores. The untouched starter emits no waveform.
- `audit.sh` checks the frozen task and the confirmation seed in the tagged image. The public smoke is separate from the private audit script.
- `r0-reproduction.log` is the same recovered submission with the archived grader. Trial checksums and the comparisons are stored here. The installer and editing history live in ../a-controls/r0_winner.
- `panel/` contains the earlier four-population calibration study. `python3 -B panel_metrics.py` recomputes margins against the final ceilings. The logs, including the old ceiling values, remain intact. `experiments/` contains earlier generator and calibration work with provisional limits. Pilot controls stopped during recalibration are marked as aborted. They do not contribute to the final results.

To reproduce the full run from the benchmark root, set A to this task's authoring directory and rebuild the tagged image with the frozen environment. The launcher uses the installed solution under tasks and the selected test directory.

```bash
id=bme-180-naturemachin-cardiac-health-assess
A="$PWD/authoring/$id"
docker build -t "bmebench-a-$id:r1" "$A/round1/frozen/environment"
trap 'docker rmi -f "bmebench-a-$id:r1" || true' EXIT
"$A/round1/audit.sh"
for suite in frozen/tests confirmation; do
    for i in 1 2; do "$A/run" oracle "$A/round1/$suite"; done
done
for kind in r0_winner strong_competent_baseline decoupled_or_static instantaneous standalone_bypass nop; do
    "$A/run" "$kind" "$A/round1/frozen/tests"
done
```
