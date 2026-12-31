# Retrieve cardiac studies from short electrical recordings

A lab needs a compact ECG representation that retains ventricular geometry across acquisition shifts. Calibration subjects have paired electrical and mechanical observations. Mechanical measurements are partial, noisy sections of a moving chamber. The new ECGs arrive before the searchable study collection. Neither stream includes reference volumes.

Complete the two missing stages in the existing system in `/workspace`. Implement `EchoViewAggregator.project` in `EchoViewAggregator.py` and `encode` in `processing.py`. The first supplies view tokens for the study aggregator. The second transfers the paired information to ECG-only volume estimates. These estimates also determine bidirectional alignment and phenotype retrieval. Keep the provided normalization, pooling, transport and scoring interfaces intact.

Read `CONTRACT.md` for signal conventions, call order, physical validity rules and all acceptance limits. Run `python3 smoke.py` for an interface check. Deliver the changes in place. Everything must work offline on two CPU cores, deterministically, with no additional downloads. Use this synthetic system only for benchmark evaluation.
