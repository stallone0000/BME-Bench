# Track a moving heart with two receive paths

A full calibration view precedes an accelerated sector cine. Each frame allows twelve focused transmits, but the calibrated receiver can process only four of them. The other eight readings can drift, clip or contain transient clutter. Preserve real changes in tissue appearance while reconstructing the image that a fully calibrated scan would have produced.

Complete `/workspace/perception.py` and `/workspace/selection.py` in the supplied scanner. Maintain four causal image histories, quantify uncertainty and commit an ordered batch for the next frame. The first four positions assign the calibrated receiver. Its coverage of moving interfaces and the refresh of the whole sector both count.

Read `/workspace/CONTRACT.md` for the exact interface, observation model, budgets and acceptance criteria. Leave other workspace files unchanged. Run `python3 smoke.py` in `/workspace` for an interface check. Evaluation is offline and CPU-only on synthetic cardiac cines.
