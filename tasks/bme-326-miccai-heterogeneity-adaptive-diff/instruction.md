# Recover the missing MR contrast

A whole-body PET/MR research pipeline has retained a fast magnitude MR image, a PET slice, and a noisy intermediate translation state. Recover both the coil-corrected source and the T2-weighted endpoint. High tracer uptake can mark a lesion or normal physiology. Restoring signal indiscriminately at every hotspot can produce a plausible image with significant local errors.

Work in `/workspace`. Implement `Diffusion.correct_source` in `diffusion.py` and `MedicalRunner.predict` in `runner.py`. The first output is scored and feeds the second stage. The second stage must return a standardized residual for the existing endpoint conversion. Keep the surrounding engine intact.

Read `CONTRACT.md` for the acquisition model, tensor conventions, edit boundaries and acceptance limits. Run `python3 smoke.py` to check the interface. It contains no quality test. The hidden evaluator runs offline on CPU, scores twelve protocols independently and also checks the average of each metric. Every limit must pass. The images are synthetic research phantoms.
