# Identify ventricular wall mechanics

A biaxial apparatus measures the combined response of two bonded myocardial layers. Their fiber angles, passive stiffnesses, contractile strengths and activation delays differ. They share a viscous response. The three load channels can drift, slip, lose contact and recover during a beat. A second imposed deformation will test whether your identified tissue transfers to a different motion.

Extend the solid mechanics code in `/workspace`. Implement `materiallaw.response` in `solid_material.py` and `kinematics.identify` in `solid_kinematics_constitutive.py`. The first returns noise-free stress for a specified tissue. The second estimates physical parameters from the corrupted experiment. The verifier calls these methods directly. Keep the existing kernel prefixes intact.

Read `CONTRACT.md` for frames, units, measurements, submission rules and all scoring limits. Run `python3 smoke.py` for an interface check. The smoke check alone says nothing about accuracy. Work offline on CPU.
