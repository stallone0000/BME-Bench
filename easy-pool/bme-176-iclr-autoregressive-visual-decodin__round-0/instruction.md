# Recover the repeated visual target

A rapid visual presentation system has lost the association between event markers and target images. Each of six EEG recordings contains the same target embedded among unrelated flashes. Its position can change between recordings. Treating a confident response to a distractor as the target can produce a convincing, misplaced reconstruction.

Complete the offline decoder in `/workspace`. Implement `infer` in `inverse.py` and `VAREEG.render` at the end of `models/var_eeg.py`. Recover event probabilities and conditional visual coordinates from the measured potentials, and return all four contrast maps from the frozen instrument. Preserve the supplied model and calibration. This is a simulated research instrument with arbitrary signed contrast units.

Read `CONTRACT.md` for the acquisition law, allowed changes, interfaces, numerical checks and six error budgets. Run `python3 smoke.py` for an interface check. The verifier imports the two edited modules in a clean CPU process. No network, checkpoint download or fitting stage is needed.
