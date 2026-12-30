# Restore a contactless sleep monitor after a sensor change

A pressure pad has replaced the laboratory sensors used to calibrate a sleep monitor. Bed vibration reaches the pad along several paths, and loading changes as the sleeper moves. A second, unloaded film records the vibration. The existing monitor expects synchronized physiological channels. Substituting the pad trace directly distorts both beat timing and respiratory event probabilities.

Implement the missing signal processing in `ForceExtractor.__call__` in `/workspace/extractors.py` and `Monitor.transfer` in `/workspace/model.py`. Recover three physical waveforms, then supply the two laboratory-equivalent channels the monitor needs. Preserve the fixed monitor and its calibration.

Read `/workspace/CONTRACT.md` for the sensor model, allowed edits, timing conventions, scoring and strict limits. Work offline in `/workspace`. Run `python3 smoke.py` there to check the interfaces. The smoke test makes no accuracy assessment. Evaluation uses independent synthetic bench recordings. This is an engineering test, with no clinical use.
