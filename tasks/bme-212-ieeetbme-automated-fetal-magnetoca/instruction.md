# Recover two moving cardiac sources

An abdominal magnetometer array records overlapping fetal and maternal activity. Only two components are available at most sites. Movement changes the mixing geometry during each recording, and some channels carry interference. The research team needs both signed three-dimensional cardiac waveforms and the locations that produced them. Getting the rhythm right while distorting vector morphology or leaking maternal beats into the fetal estimate can invalidate the reconstruction.

Complete the two inverse stages in `/workspace/fmcg/fitting/inverse_solver.py` and `/workspace/fmcg/fitting/_inverse_utils.py`. The existing reconstruction path calls both stages. Return results on the original clock in physical units. The evaluator also uses your estimates to predict the fetal signal on unobserved axes.

Read `/workspace/CONTRACT.md` for the interfaces, physical constraints and all scoring rules. Run `python3 smoke.py` from `/workspace` for an interface check. Work offline on CPU. This is a synthetic reconstruction benchmark for research use.
