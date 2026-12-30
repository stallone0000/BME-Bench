Repair the regional perfusion engine in `/workspace`. A bench scanner records two tracer passages through the same tissue at different initial pressures. Each image mixes neighboring regions as the readout shifts. Vessel candidates include delayed returns. Even a good fit to the recorded intensity can give a misleading transit time or pressure response.

Implement the two extensions in `core/preprocessing.py` and `core/roi_fit.py`. Recover a shared input per strip and estimate local hemodynamics, delivery and vascular contamination. The fixed pipeline will use your estimates to reconstruct tissue concentrations, produce perfusion maps and simulate a third pressure condition. All three must describe the same physical system.

Read `CONTRACT.md` for units, model conventions, acquisition uncertainties, bounds and grading. Work offline with the installed CPU stack. Run `python3 smoke.py` for an interface check. It does not measure accuracy. Your edited modules are the submission.
