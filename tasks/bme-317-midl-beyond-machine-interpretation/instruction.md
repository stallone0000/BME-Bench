# Restore a diagnostic ECG series for paired report review

An acquisition service has retained ventricular time marks, but its 12-lead signals contain substantial interference. Each site has a small archive of machine reports paired with expert corrections. Recover the individual beats in physical units and supply waveform descriptors that let the existing reader transfer those corrections to new recordings. Protect statements the machine already got right.

Work in `/workspace`. Implement `restore` in `ecg_data.py` and `encode` in `ecg_loss.py`. The supplied filters, paired objective, report reader and batch driver are fixed. Read `CONTRACT.md` for the two interfaces, physical invariants and all grading rules. Run `python3 smoke.py` for a shape check after implementing both hooks.

This is an offline synthetic signal benchmark. Outputs have no clinical use. Submit your edits in place.
