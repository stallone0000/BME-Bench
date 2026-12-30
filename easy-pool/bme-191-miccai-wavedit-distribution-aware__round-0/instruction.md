# Budgeted 3D T1 synthesis

A volumetric synthesis service supplies a conditional velocity field and a changing uncertainty estimate for each frequency band. Its current sampler loses small structures late in the trajectory. Its training diagnostic also reduces the spatial uncertainty information to a scalar. The imaging team needs a reproducible endpoint, an intermediate state and a map of accumulated prediction risk for the same noise draw.

Work in `/workspace`. Read `CONTRACT.md`, then update both `sampling.py` and `objective.py` in place. Keep the supplied volume driver and transform intact. Each volume has a strict allowance of 32 calls to the service, shared by all outputs. Accuracy is checked across acquisition and anatomical changes, with separate limits for individual volumes.

Run `python3 smoke.py` to check the interface. This small CPU check does not measure accuracy. No downloads, training runs or external services are needed.
