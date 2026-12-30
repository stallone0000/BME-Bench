Repair the two-view skull reconstruction system in `/workspace`. The scanner produces a pair of imperfect radiographs and a coarse anatomical atlas. Recover the normalized bone volume, preserving thin cortex and local openings even when motion and detector response are uncertain. The atlas alone cannot resolve which gaps are present.

Work in `back_pro.py` on the differentiable detector-to-volume operator and the refinement stage of the existing module. Use the supplied CUDA scanner. The verifier calls this module directly and checks its derivatives, physical constraints, and reconstruction on unseen synthetic acquisitions. It also evaluates how the reconstruction would appear from another angle.

Read `CONTRACT.md` for the complete interface, acquisition model, and scoring rules. Run `python3 smoke.py` for a shape check. It does not measure correctness. Work offline, without external data or checkpoints. This is a phantom experiment for engineering evaluation only.
