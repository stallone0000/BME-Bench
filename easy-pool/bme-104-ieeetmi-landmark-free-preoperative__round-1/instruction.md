Repair the two-stage registration engine in `/workspace` for a stream of partial laparoscopic views of a CT-derived liver mesh. During retraction, an entire region moves out of sight. Its response depends on the applied load and the anatomy's earlier motion. Calibration drift and corrupted ranges can mimic deformation. Your registration is committed before the next acquisition arrives.

Complete `Matching.forward` in `models/matching.py` and `Deformation.register` in `models/deform.py`. You may add Python modules under `models/`. Keep the fixed operators and adapter intact. Submit your changes in place.

Read `CONTRACT.md` for the measurement model, causal state, interfaces, geometry barriers and accuracy limits. Run `python3 smoke.py` to check the fixed interface. It does not exercise the estimators. The offline CPU verifier replays both stages and the entire mechanical history from the submitted numbers.
