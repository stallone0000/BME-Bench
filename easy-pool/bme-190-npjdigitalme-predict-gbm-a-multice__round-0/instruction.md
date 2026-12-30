# Longitudinal target audit

A retrospective brain radiotherapy study compares two equal-volume treatment targets. A coarse alignment of the follow-up MRI leaves enough local error to change which parts of a recurrence appear covered. The current planning code also interprets a physical margin in voxel units.

Complete the two in-memory stages in `/workspace/preprocessing/norm_ss_coregistration.py` and `/workspace/evaluation/evaluate.py`. Estimate both directions of the nonlinear anatomical correspondence from the paired scans. Recover the two targets on the baseline grid and quantify their coverage of enhancing disease and of the full recurrent core. Follow-up information is for alignment and retrospective scoring only. It must never affect target selection.

Read `/workspace/CONTRACT.md` for the interfaces, imaging assumptions, physical conventions and all grading criteria. Keep the existing pipeline operational. An alternate executable will not be used. The small `python3 smoke.py` check exercises the interface only.

Work offline on CPU. The inputs are synthetic research phantoms. This is a geometric comparison, with no prescription or dose calculation.
