# Recover an attended image from counterphase visual EEG

An attended image and an unattended foil recur among unrelated flashes. The event logger lost the image-to-slot assignments. A display controller can also reverse the contrast of a whole run. Its optical monitor shares electrical interference with the scalp recorder. A sharp image of the foil or a contrast-reversed target would misrepresent what the participant attended to.

Complete `inverse.infer` in `/workspace/inverse.py` and `VAREEG.render` below the marker in `/workspace/models/var_eeg.py`. Release target probabilities and conditional visual coordinates after four runs and again after six. The first release is irrevocable. The final coordinates drive four cumulative contrast maps through the supplied instrument.

Read `CONTRACT.md` for the acquisition law, interfaces and grading limits. Run `python3 smoke.py` for a minimal interface check. This is a simulated research instrument. All CPU dependencies and model parameters are local.
