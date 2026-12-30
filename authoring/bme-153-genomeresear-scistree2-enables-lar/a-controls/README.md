# Private Round 2 evidence

`run2.sh` launches one disposable offline ARM64 container per label. Reproduction commands are in the private Role A report. The final verdicts, per-case metrics, transcript hashes and process logs are under `logs/round2/<label>/`. Treat only the runs checked by `audit2.py` as final evidence.

- `archived` uses the recovered winning edits with the archived verifier. `r1_winner` applies those edits to the same starter files and runs the current verifier. See `r1_winner/trajectory.sha256`, `recover.py`, `install.sh`, `source/`, `files.sha256` and `original.json`. The trajectory path is relative to the benchmark root.
- `strong_competent_baseline` and `decoupled_or_static` install the full reference, then replace only the monitor class. Their previous versions remain as `model_r1.py` in those directories.
- `standalone_bypass` is an independent average-linkage atlas. `nop` is the untouched starter.
- `dev` and `fresh` plus their `_repeat` runs use the complete reference. `prepare2.py` checks all task hashes against the locked manifest and creates the private validation suite with the offsets saved in `seeds2.json`.
- `protocol2.py` runs in Docker via `check2.sh`. It exercises the simulator with deterministic sources and independently computed trajectories. `audit2.py` checks the original quality results, controls, pooled scores, individual limits and replay digests. `report2.py` generates the report and status after that audit. `handoff2.py` scans all task files including the expanded NPZ archive and publishes only hashes of public files.
- `pilot2`, `balance`, `reserve`, `deep`, `mid` and `feedback` are private development experiments for panel allocation, history filtering and reporting. Pilot results only use the development bank. Some were evaluated on preliminary shorter series. No pilot score is substituted for a full run.
- Files without a Round 2 designation from previous rounds are historical. See `README-round1.md` for the previous workflow.
