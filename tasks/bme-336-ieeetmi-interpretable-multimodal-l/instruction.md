# Recover two cardiac views from repeat cine scans

A follow-up examination has two accelerated acquisitions per view. The diaphragm moved during the acquisition, some phase encodes are unreliable, and the detector can misplace even a seemingly precise landmark. The archived cine shows the same subject at a different loading state. The downstream assessment needs a common frame of reference without losing actual changes in ventricular contraction or atrial filling.

Extend the registration and reconstruction path in `/workspace/preprocess_reg.py`. Estimate the acquisition geometry and return corrections to the registered stacks for both views. The evaluator repeats the stack transformations and checks geometry, image, boundary, temporal and joint feature errors. Both the pooled study and every acquisition group must pass.

Read `/workspace/CONTRACT.md` for the interface and quantitative criteria. Run `python3 smoke.py` in `/workspace` for an interface check. The task is offline and CPU only. Work with the supplied numerical stack. Leave the shared operators unchanged. Additional local modules are allowed. The synthetic studies are for engineering evaluation only.
