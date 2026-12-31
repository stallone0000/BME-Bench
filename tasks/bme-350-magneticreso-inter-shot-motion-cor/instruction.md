# Recover perfusion from a moving segmented scan

A research scanner acquires each of two 3D contrasts in four shots. Head motion, receiver phase drift and spatial aliasing all affect the small difference between them. Your task is to recover the two registered volumes and the acquisition state of every shot from the supplied multi-coil backprojections.

Work in /workspace. Repair the sparse pull operator in mrtk/math/rigid_transform.py and complete ASL.reconstruct in mrtk/recon/mr3d.py. The existing pipeline handles acquisition data and forwards your results through the scanner model. A separate program will not be called.

Read CONTRACT.md for the interface, conventions and acceptance criteria. Run python3 smoke.py for a tiny interface check. Use only local CPU resources. The hidden evaluation uses synthetic research phantoms. No patient care or clinical decisions are involved.
