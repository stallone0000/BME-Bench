# Recover a follow-up brain MRI study

A scanner transfer has left only part of a four-contrast brain examination usable. A registered estimate of normal tissue and a site calibration panel are available. Recover the clean study and delineate viable enhancing tissue, tumor core and whole tumor in the presence of postoperative cavities. Work on the supplied synthetic crops only.

Implement both inference extensions in `/workspace/fusion.py` and `/workspace/branches.py`. The shared engine consumes your calibrated maps, combines contrast evidence and spatial context, and runs a paired reconstruction and segmentation readout. Keep its operators intact. You may add local helpers and compile native code in the workspace. No separate prediction executable is scored.

Read `/workspace/CONTRACT.md` for the acquisition conventions, permitted edits, interface, scoring and resource limits. Run `python3 smoke.py` from `/workspace` to check the interface. The starter already runs. Smoke success says nothing about reconstruction or segmentation accuracy.
