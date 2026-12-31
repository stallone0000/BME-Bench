# Recover fine duct structure from a short MR scan

A short 3D fluid-sensitive acquisition has been separated along its fully sampled readout axis. Several acquisition segments disagree in phase, many phase-encoding locations are missing, and fine branches can vanish even when the measured samples fit well.

Complete the preprocessing and image regularizer in the existing reconstruction package. Implement `align` in `/workspace/recon/data/transforms.py` and `regularize` in `/workspace/recon/models/resnet.py`. Design both for one scan at a time. The fixed pipeline fits a final stage using withheld samples and returns a complex volume. It consumes only your two modules. A separate reconstruction CLI or saved image will have no effect.

Read `/workspace/CONTRACT.md` for the array conventions, physical constraints and scoring rules. Work offline on CPU, without outside training data. Run `cd /workspace && python3 smoke.py` to check the interface. The check does not measure reconstruction quality.
