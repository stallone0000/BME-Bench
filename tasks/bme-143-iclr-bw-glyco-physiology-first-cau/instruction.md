# Recover and control glucose under coupled lag and uncertainty

Finish the observer and infusion controller in the virtual pump at `/workspace`. A five-minute interstitial sensor sees meals and insulin late, suffers correlated noise, sporadic glitches, multi-step dropouts, and sustained offsets that may stop abruptly or recover gradually. Commanded insulin traverses a two-interval delivery pipeline before entering subcutaneous tissue, and true insulin absorption, gut absorption, basal equilibrium, and time-varying insulin sensitivity all differ from the nominal onboarding profile. Carbohydrate announcements can be missing, heavily misreported, or delayed, and mixed meals can produce delayed secondary waves.

At every sample, reconstruct plasma glucose, report two counterfactual glucose forecasts, and command the next five minutes of insulin delivery. Each command enters the delivery pipeline and alters the patient you will observe next. Abrupt commands, unsafe excursions, inaccurate lower-tail forecasts, high glycemic risk, sustained hyperglycemia, or poor control in even one operating regime can each fail the run.

Read `CONTRACT.md` for the physical model, units, timing, pipeline delay, edit boundaries, and exact scoring. Complete both `observer.py` and `controller.py` in place. You can run `python3 smoke.py` for a small interface check. The verifier runs your code offline on CPU and drives the patient itself.

This exercise is for simulated patients only. Do not use it to guide treatment or operate a device.
