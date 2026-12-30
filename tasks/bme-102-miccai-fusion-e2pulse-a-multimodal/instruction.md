# Recover a pulse from two unsynchronized cameras

A contactless pulse monitor has a frozen waveform decoder. Its wrist camera measures rapid changes, while a facial camera records a smoother color signal. Motion can dominate both recordings, and the effective delay between sites changes during a recording. Preserve the upstroke, the small dip and rebound after systole, and the timing of individual beats.

Complete the two missing stages in `/workspace/train_utils/data_loader.py` and `/workspace/train_utils/model_handler.py`. Your code must produce both calibrated traces on the wrist clock and estimate the inter-camera registration. The grader checks the calibration of both traces and feeds them through the supplied decoder. A separate prediction program has no effect.

Read `/workspace/CONTRACT.md` for the acquisition model, interfaces, waveform checks and all numerical limits. Use `python3 smoke.py` in `/workspace` to check the interface. The smoke test makes no quality assessment. Work offline on CPU and leave the decoder and its parameters intact.
