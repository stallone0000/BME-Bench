# Recover electrical beats from a contactless chest sensor

A programmable cardiac phantom produces two chest vibrations per cycle. A 50-channel displacement sensor records them along with interference. Its viewing angle changes during a run. The controller reports how many cycles it drove, but the electrical trigger trace is missing. Your task is to recover the electrical beat times and the two shape controls that drive our ECG readout.

Implement both missing inference heads in `/workspace/nets/decoder.py` and `/workspace/nets/ODE_solver.py`. Work below the edit markers. The fixed readout converts your estimates into a continuous voltage trace and individual cardiac cycles. Errors in timing and shape can compound in the resulting ECG.

Read `/workspace/CONTRACT.md` for the instrument calibration, allowed edits, input and output conventions, and all acceptance criteria. Use the installed offline CPU stack. Run `python3 smoke.py` from `/workspace` for a basic interface check. The smoke record carries no accuracy information.

This exercise uses simulated signals only. The resulting software is for bench evaluation and has no diagnostic validation.
