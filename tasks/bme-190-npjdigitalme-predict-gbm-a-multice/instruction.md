# Longitudinal brain MRI and target coverage

Freeze two equal-volume radiotherapy targets from the baseline exam. Use the postoperative MRI to measure recurrence coverage in two ways, by occupied baseline tissue and by conserved follow-up volume. The axial and coronal acquisitions share a phase distortion with opposite signs. Packet pose, local signal compression and slice history affect what each stack records. The surgical bed has lost some of its anatomical landmarks.

Complete the in-memory stages in `/workspace/preprocessing/norm_ss_coregistration.py` and `/workspace/evaluation/evaluate.py`. Return mutually consistent anatomical fields, both targets and their audits through the fixed `pipeline.evaluate` entry point. Read `/workspace/CONTRACT.md` for the full acquisition model, interface and grading rules. Run `python3 smoke.py` for an interface check.

Work offline on CPU. This synthetic research task concerns geometric coverage only. It involves no treatment prescription or dose calculation.
