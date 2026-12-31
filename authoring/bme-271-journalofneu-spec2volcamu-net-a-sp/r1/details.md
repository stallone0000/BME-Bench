
- `r0_winner` installs the unedited recovered submission. Seven model-writing commands were replayed from the Harbor rollout against the archive. The replay and byte comparison are documented next to the model. Its SHA-256 is `bc4aee75006d97c0dfcce3873027dc7cc7608d60b48d0d3604a395a6d8c75ff9`.
- `strong_competent_baseline` uses the full Round 1 encoder, spatial regression with tissue offset, a marginal gain over plausible histories and sensitivities, and robust leverage-adjusted smooth regression on both neighbors and the local trace. Its source error equals the oracle's. It exceeds the Active ceiling in every regime.
- `per_run_nominal_cap` re-estimates each run's tuning and interference at the nominal montage, with the full coupled decoder. This isolates the effect of cap displacement.
- `decoupled_or_static` pairs the full new encoder with the archived oracle's robust independent linear hemodynamic fits.
- `standalone_bypass` implements a direct dual ridge reconstruction and nominal spectral source reconstruction. It passes the public smoke. The enclosing AST check rejects the changed cascade.
- `nop` leaves the unimplemented starter untouched.

## Reproduction

Build the task environment with tag `bmebench-a-bme-271-journalofneu-spec2volcamu-net-a-sp:r1`. From the private authoring directory, run `r1/run.sh LABEL oracle` for development or append the absolute path to `r1/validation` for holdout. Use a new label per run. Replace `oracle` with a control directory name for a negative test. The harness uses two CPUs, 4 GiB, network isolation, four two-thread environment caps, automatic removal and an exit cleanup trap. The verifier itself narrows its numerical libraries to one thread. These are manual Docker runs of the task verifier. The final evidence sits in `r1-runs/<label>/{results.json,reward.txt,run.log}`. Pilot and tuning logs are exploratory only. Run `python3 r1/evidence.py` to check the locked manifest, holdout delta, repeats, headroom, controls and archive replay.
