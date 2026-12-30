# Keep an echocardiography review stream calibrated

An echo reporting service compares generated findings against reference annotations. Its extraction modes disagree on attachment, assertion and measurement boundaries. Unmatched findings consume limited review capacity. Outstanding work and recent transfers change which extraction mode will handle subsequent fields.

Implement `RelationExtractor.decode` in `relation.py` and the `audit` branch of `compute_reward` in `rewards.py` in the existing package. Each call commits 16 equally weighted interpretations of the arriving batch. Each interpretation continues its own review history. The viewer needs reliable distributions of annotations, complete clinical facts, review load, diverted work and cumulative content agreement.

Read `CONTRACT.md` for the full interface, causal model, resource limits and five simultaneous accuracy requirements. Run `python3 smoke.py` for a minimal interface check. Use the supplied evidence offline on CPU. The findings, service policies and pressures are synthetic. This exercise makes no treatment decisions.
