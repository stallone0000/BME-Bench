## Freeze and audit

Development used 185612, with 651433 as an additional calibration seed. Initial diagnostics exposed false primary detections on strong sidelobes during alternans. The reference now suppresses nearby competing maxima and includes primary energy in its sequence likelihood. The calibration runs under `r1/exploratory` used provisional gates and are excluded from final receipts.

The final 25 task files were frozen before drawing 245720242 from system randomness for validation. That draw is saved in `r1/validation.seed`. Validation changes only the SEED line of the simulator via a read-only mount. Each session uses an independent NumPy seed vector containing the root seed and the zero-based regime and session indices. The generator parameters, scoring, limits, public files and installed oracle stay fixed. These runs establish deterministic performance on the two measured suites. Arbitrary future random suites can differ, particularly in their peak extrema.

In `r1/probe.log` the input audit checks all 320 sessions across the two seeds, including start and end margins, R intervals, shapes, controls, finiteness, nominal norms and session kernel constancy. It records whole-suite digests. The transport probe modifies all earlier output buffers on each later call. All eight previously copied arrays remained intact across two sessions, and the second session began at epoch zero. The batched readout matched separate session renders bitwise on 192 beats. The public audit covers all 25 task files and relative names, and `r1/check_switch.py` checks the 30 numeric thresholds and all trusted module copies.

## Reproduction

Run from the repository root on ARM64 with the local neuro-signal base image available. The commands below write new receipts in the named directories. The wrapper runs Docker with automatic removal, networking disabled, two CPUs, 4 GiB of RAM and no GPU. Only the chosen solution or control and the verifier are mounted read-only. The grader writes to the per-run log mount.

```bash
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
t="$PWD/tasks/$id"
a="$PWD/authoring/$id"
tag="bmebench-a-$id:r1"
(cd "$t" && sha256sum -c "$a/r1/freeze.sha256")
docker build -t "$tag" "$t/environment"
(
    cd "$a/r1"
    ./run.sh oracle dev
    ./run.sh oracle repeat
    ./run.sh oracle validation "$(cat validation.seed)"
    ./run.sh oracle repeat-validation "$(cat validation.seed)"
    for control in r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
    do
        ./run.sh "$control" dev
    done
    bash probe.sh
    python3 check_switch.py
    python3 evidence.py
)
docker rmi -f "$tag" || true
```

The script `r1/evidence.py` recomputes all available aggregates from session rows, checks coverage, rewards, duplicate runs, headroom and runtime, and writes the numeric tables and status. The file `r1/receipts.sha256` covers the controls and run artifacts relative to this authoring directory. To rerun the historical comparison, mount `easy-pool/bme-123-ieeetmc-radarode-an-ode-embedded-d__round-0/tests` at /tests in place of the active tests with the preserved winner. The original and current environment/nets trees are identical. Run `r1/replay_check.py` with the original trial verifier/results.json path to compare the archived and replayed receipts.
