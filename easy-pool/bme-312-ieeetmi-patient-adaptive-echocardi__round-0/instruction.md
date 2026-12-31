# Recover a moving heart under a focused transmit budget

A scanner can afford one full calibration view before switching to a fast cine mode. During the cine it can acquire only twelve focused lines per frame. Each decision commits the next batch before the next echo arrives. Tissue motion can move a bright interface several samples away from its calibration location, and a quiet-looking region may simply be undersampled.

Complete the existing scanner in `/workspace/perception.py` and `/workspace/selection.py`. Maintain four plausible image histories, reconstruct the current polar B-mode image, and steer the next batch from the current belief. Your work must run inside the supplied scanner loop. Keep the other workspace files unchanged.

Read `/workspace/CONTRACT.md` for the exact time convention, data types, physical constraints, loss definitions and acceptance limits. Run `python3 smoke.py` from `/workspace` for a small interface check. The evaluation is offline, deterministic and CPU-only. It scores the resulting closed-loop acquisitions and reconstructions on synthetic cardiac cines. No clinical data, external weights or training service are needed.
