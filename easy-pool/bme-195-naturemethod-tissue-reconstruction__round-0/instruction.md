# Recover a section after spatial barcode loss

Only a subset of nuclei in a thin tissue section retained reliable spatial tags. A shared molecular panel covers the entire section. Two proximity captures on the unplaced nuclei will become available during reconstruction. The lab needs an early map before either capture, an estimate of large-scale geometry after the first capture, and a final map that preserves both absolute locations and local neighborhoods.

Complete the section encoder and coordinate denoiser in `/workspace/models/self_attention.py` and `/workspace/models/model.py`. The existing sampler will call them on each section. Keep every mapped nucleus fixed and respect the order in which evidence arrives. A separate command-line predictor will not be run.

Read `/workspace/CONTRACT.md` for the measurement model, interface, frame, and scoring rules. Work offline on CPU. Run `cd /workspace && python3 smoke.py` to check the interface. It provides no quality assessment.
