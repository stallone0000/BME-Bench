A wrist monitor on a moving critical-care bed reports apparent activity during rest. The wireless bed reference can jump in time at packet boundaries. The contact between the wrist and its support also changes with posture and recent movement. A correct monitor must preserve small, genuine movements through these changes, electronic disturbances and missing packets.

Repair the existing monitor in `/workspace/preprocess.py` and `/workspace/model.py`. Recover the wrist acceleration, produce the aligned temporal and spectral views and pass them through the frozen whole-shift mobility readout. Read `/workspace/CONTRACT.md` for the acquisition model, interface and all acceptance limits. Run `python3 smoke.py` for a minimal interface check.

Evaluation runs offline on two CPU cores and imports the monitor directly. This is a synthetic sensor qualification exercise with no patient data or treatment decisions.
