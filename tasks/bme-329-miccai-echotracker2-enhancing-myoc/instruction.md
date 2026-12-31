Restore myocardial point tracking in the offline echocardiography pipeline in `/workspace`. An operator has marked an ordered wall contour on one frame of a complete beat. Recover the same tissue points throughout the sequence, including frames before the annotation. The reconstructed wall will be used for both regional shortening and global strain measurements.

Implement the patch encoder in `encoder.py` and the joint trajectory update in `tracker.py`. The supplied engine handles imaging features, point sampling, correspondence volumes and execution. Leave it unchanged. No external data or model weights are available.

Read `CONTRACT.md` for the array conventions, physical constraints and acceptance thresholds. Run `python3 smoke.py` for an interface check. It gives no accuracy score. This is a phantom engineering exercise for research use only.
