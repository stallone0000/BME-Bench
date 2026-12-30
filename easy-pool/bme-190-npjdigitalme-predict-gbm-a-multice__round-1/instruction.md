# Longitudinal target audit under interleaved motion

Two equal-volume brain radiotherapy targets must be frozen from the baseline exam. The follow-up MRI contains two orthogonal stacks acquired with different packet motion and opposite phase-encoding distortion. Surgery has removed some of the tissue landmarks. How much recurrent disease falls inside each target depends on the anatomical correspondence and on which exam defines the volume measure.

Complete the in-memory registration and evaluation stages in `/workspace/preprocessing/norm_ss_coregistration.py` and `/workspace/evaluation/evaluate.py`. Recover the two anatomical displacement fields and produce the baseline targets and both coverage audits through `pipeline.evaluate`. Read `/workspace/CONTRACT.md` for the acquisition model, interfaces and scoring rules. Run `python3 smoke.py` for an interface check.

Work offline on CPU. This is a synthetic geometric research benchmark. It involves no treatment prescription or dose calculation.
