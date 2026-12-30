# Keep an echocardiography review stream calibrated

An echo reporting service compares generated findings with approved annotations. Extraction modes disagree on attachments, assertions and measurement boundaries. Unmatched facts consume review capacity. Certain unsupported additions also trigger delayed second reads. Due callbacks and cumulative diversions change how the service handles incoming evidence.

Implement `RelationExtractor.decode` in `relation.py` and the `audit` branch of `compute_reward` in `rewards.py`. Each call commits 16 equally weighted interpretations of the arriving batch. Each interpretation continues its own review history. The viewer needs reliable distributions of annotations, complete clinical facts, service loads and cumulative agreement across overflow and handoff conditions.

Read `CONTRACT.md` for the interface, causal model, resource limits and six simultaneous accuracy requirements. Run `python3 smoke.py` for a minimal interface check. Use only the supplied evidence and offline CPU environment. The findings, policies and workloads are synthetic. This exercise makes no treatment decisions.
