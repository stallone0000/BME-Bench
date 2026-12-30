Repair the registration engine in `/workspace`. It must place an entire CT-derived liver mesh in a laparoscope camera frame from a single partial observation. The observation has unknown depth scale, unreliable dense descriptors and gaps. The liver has also changed shape. A plausible outline alone can hide a large displacement of tissue behind the observed surface.

Complete `Matching.forward` in `models/matching.py` and `Deformation.register` in `models/deform.py`. You may add Python modules under `models/`. Keep the fixed reconstruction operators and adapter intact. Submit your changes in place.

Read `CONTRACT.md` for array conventions, the model interface, safety constraints and quantitative requirements. Run `python3 smoke.py` to check the fixed interface. It does not evaluate your estimators. The verifier runs offline on CPU and reconstructs both stages from your outputs. All pooled, group and individual limits must hold in one run.
