# Preserve a lesion review under capture uncertainty

A quality team reviews a six-class skin lesion decision system. The same lesion can look different between phone captures, and its symptom record may be incomplete. Each review includes a weighted population of plausible paired examinations. The review console can retain only 19 pairs. It must preserve the diagnostic distribution, the behavior of malignancy risk near different cutoffs and the evidence attributed to the photograph and chart.

Complete the calibration and review code in `/workspace/src/ensemble.py` and the explanation code in `/workspace/src/interpretability_vision.py`. The frozen inference pipeline calls both modules directly. Keep the existing entry points. Follow `/workspace/CONTRACT.md` for the exact audit, units, tolerances and resource limits.

Use `python3 smoke.py` in `/workspace` for a small interface check. Work offline on CPU. All examinations are synthetic and the output is for model validation only.
