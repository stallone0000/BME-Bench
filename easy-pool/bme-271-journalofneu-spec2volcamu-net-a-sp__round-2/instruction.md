# Recover regional brain activity from contaminated EEG

A paired EEG and functional imaging calibration run is followed by two EEG-only runs. The cap is reseated between runs. Spectral peaks and interfering fields can change. The recording scale switches without a log. A separate, slowly switching physiological state leaves a weak spatial signature in the EEG and alters vascular reactivity. Neither state sequence is available. Regional vascular responses depend on recent activity and can spread into neighboring territories. For each subject, recover signed regional modulation from the scalp spectrograms and reconstruct the missing single-volume BOLD contrasts. Large artifacts can mimic genuine responses. The reconstruction must preserve strong activations while suppressing spurious activity in quiet regions.

Work in `/workspace/model.py`. Implement the two missing methods inside the supplied encoder and volume decoder. The acquisition and spatial transforms in `instrument.py` are fixed parts of the system. The two stages execute separately in grading. Only the specified arrays cross that boundary.

Read `/workspace/CONTRACT.md` for the acquisition model, units, exact interfaces, limits and scoring rules. Run `python3 smoke.py` for an interface check. It gives no accuracy feedback. Keep the implementation deterministic, offline and CPU-only. Use only the supplied environment.

This is a synthetic reconstruction experiment. The outputs are unsuitable for clinical interpretation.
