Repair the sparse-contour dose predictor in `/workspace`. A CT crop has only short strokes inside a target, a sensitive organ and background. Complete the anatomy and predict a conformal normalized dose field through the existing two-resolution decoder. Coverage, hot regions, normal-tissue spill and organ exposure all count, including in the worst acquisition or geometry group.

Implement `encode` and `refine` below the editable marker in `prototype.py`, and `decode` below the marker in `guidance.py`. The fixed pipeline invokes these functions directly. You may add local Python helpers. Read `CONTRACT.md` for the array conventions, fixed operators and acceptance limits. Run `python3 smoke.py` to check the interface. Its tiny synthetic example has no quality score.

Work offline, deterministically, on CPU. No training set or pretrained checkpoint is provided. These are research phantoms only. The predicted fields are unsuitable for treatment planning.
