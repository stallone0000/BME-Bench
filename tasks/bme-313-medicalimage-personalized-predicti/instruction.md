# Recover occult spread from one scan

A research group has paired structural segmentations and a partially observed metabolic image at one time point. Uptake can fall in dense tissue. An apparent displacement may reflect the scanner, the site where growth began, or asymmetric spread around a cavity.

Complete the existing voxel model in `/workspace/glioma.py` and multimodal calibration in `/workspace/losses.py`. Recover a subject-specific source, growth parameters and visibility thresholds. Return three 3D density maps, including an earlier state and a prospective infiltration map. Your maps must agree with the model for your submitted parameters. Accuracy is graded against clean synthetic states across independent acquisition and anatomy groups.

Read `/workspace/CONTRACT.md` for the interfaces, physics and grading rules. Work offline on CPU. The tiny `python3 smoke.py` check exercises only the interface. Leave the implementation in the workspace for automatic import. No clinical decisions are involved.
