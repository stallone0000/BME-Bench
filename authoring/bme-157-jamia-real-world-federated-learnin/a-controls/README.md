# Role A repair verification

Run `bash reproduce_all.sh` here to build the ARM64 dev image and rerun the smoke, ranking regression, four oracle installations and five controls. The launcher uses offline disposable containers with a two-CPU limit, pinned thread counts and a 3 GiB memory cap. The exit trap removes the dev image. Each run replaces its own output in `repair-results/`. The private stress variant changes only the six RNG seeds in a temporary copy of the independent generator. Both the training cohort and the nine-phase assessment sequences are generated anew.

Run `python3 -B verify_evidence.py` to check receipts against the current source, compare mask and phase digests, audit cost margins and check the per-deployment baseline failures. The audit also regenerates the public manifest. A valid negative control has a verifier receipt and explicit failed checks. Installation failures and verifier crashes do not count.

The strong control runs the repaired federation and the independent 12-parameter robust affine tracker from Role B. The decoupled control fits nonlinear displacements independently, without carrying the previous phase transform forward. The bypass installs the reference tracker and fits a centralized segmentation model without federation. The archived Round 0 installer and untouched starter provide two further controls.

The earlier 20-check matrix is retained in `results/` and its superseded scripts are in `pre-repair/`. The current verifier has 47 checks. Only the named final receipts in the reproduction script contribute to the current status.
