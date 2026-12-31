# Round 2 private controls

Use the parent directory's `run.sh` with the control directory name. Run inside the prescribed image via the wrapper. Each installer edits the two permitted files or leaves them in place. The solver process receives only the standard keyword arguments. The original reference and controls from Round 1 are archived under `../r1`. The archived Round 0 control is historical.

* `r1_winner` replays the restored winning submission from the original command history.
* `strong_competent_baseline` fits all four shots, moving optics, attenuation, profile shape and the electrical event with a nominal exposure fraction of 0.245, the average of the mode centers. This is a common exposure calibration approximation.
* `shared_geometry` estimates all exposure fractions, a sparse attenuation field and shared site geometry with shot-specific amplitudes. It regularizes each amplitude separately.
* `decoupled_or_static` estimates the stimulus from a normalized smoothed difference against preactivation. It supplies the full Q1 transfer.
* `standalone_bypass` installs the final oracle's dose estimator and keeps the original blank transfer. This isolates whether the physical solver actually requires the submitted transfer.
* `nop` leaves the starter files unchanged.

Both joint baselines use the first fit without the final estimator's extra contact recovery pass. See the separate source installers and logs for exact differences.
