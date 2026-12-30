# Recover and control glucose under sensor lag

Finish the observer and infusion controller in the virtual pump at `/workspace`. A five-minute interstitial sensor sees the effects of meals and insulin late. It can also drop out or report a sustained bias. Some carbohydrate entries are inaccurate and some meals have no entry at all.

At every sample, reconstruct plasma glucose, report two counterfactual glucose forecasts and command the next five minutes of insulin delivery. The command changes the patient you will observe next. Abrupt commands, unsafe excursions, inaccurate lower-tail forecasts and poor control in even one operating regime can each fail the run.

Read `CONTRACT.md` for the physical model, units, timing, edit boundaries and exact scoring. Complete both `observer.py` and `controller.py` in place. You can run `python3 smoke.py` for a small interface check. The verifier runs your code offline on CPU and drives the patient itself.

This exercise is for simulated patients only. Do not use it to guide treatment or operate a device.
