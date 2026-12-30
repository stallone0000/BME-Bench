Repair a GPU deformable registration decoder for paired 3-D scans. The output will transport anatomy between two acquisitions in both directions. A match that looks plausible in a single slice can still move an internal boundary incorrectly, compress tissue unrealistically, or fail to map back.

Complete the paired feature projection in `/workspace/projection.py` and the registration head in `/workspace/fusion.py`. The deployed decoder owns the spatial transforms, local GPU matcher and execution schedule. Keep those components intact. There are no training data or checkpoints. Your implementation must operate deterministically on each unseen pair offline.

Read `/workspace/CONTRACT.md` for the interfaces, units, resource limits and all scoring rules. Run `python3 /workspace/smoke.py` to check integration. This small check gives no accuracy score. Leave your edited modules in place. The verifier imports them directly.
