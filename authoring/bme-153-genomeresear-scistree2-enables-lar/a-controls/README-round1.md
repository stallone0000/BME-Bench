# Private Round 1 verification material

Run `replay.sh <label>` from any working directory after building the indicated task image. The script mounts each private installer separately and uses a fresh disposable container. The main evidence is under `logs/round1/`. Each run has a reward, full case record and process log. The original winner replay was performed on the archived image contents before the environment changed, with the same Round 1 tag. The captured replay is retained under `logs/round1/original/`. The control also works with the updated starter because the edited files are unchanged.

- `r0_winner` contains an edit replay, reconstructed source and source checksums. The original log is outside the task in the trial directory identified in the Round 0 gate record.
- `strong_competent_baseline` and `decoupled_or_static` retain the complete reference atlas pipeline, replacing only the monitor class.
- `standalone_bypass` uses an independent Python tree implementation. `nop` keeps the working starter.
- `prepare_validation.py` reproduces the validation suite. Existing seed offsets are reused.
- `audit.py` checks completeness, headroom, negative controls and repeatability. `report.py` calls that audit before writing the private report and status.
- `handoff.py` scans task files and writes only public metadata to the handoff. `test_protocol.py` is a private regression test for the physical model and protocol.
- Earlier calibration runs and pilot measurements are separate from final evidence. The older numbered control scripts and grade_dev.py belong to Round 0.
