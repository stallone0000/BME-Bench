# Preserve uncertainty in echocardiography report review

A review service compares generated echo findings with aligned reference text. Its extraction heads disagree on phrase boundaries, assertion status and which finding a value belongs to. Reviewers need a small set of complete interpretations that preserves both individual annotations and the uncertainty of the clinical content score. A single best graph can conceal systematic measurement errors.

Extend the existing Python package in `/workspace`. Implement `RelationExtractor.decode` in `relation.py` and the `audit` branch of `compute_reward` in `rewards.py`. Keep the existing interfaces and scoring head intact. You may add local helpers. The evaluator calls those two APIs directly. It supplies the scored candidates, so no training, model downloads or external records are needed.

Read `CONTRACT.md` for the evidence model, output conventions, hard constraints and all five error limits. Run `python3 smoke.py` for a tiny interface check. Work offline and deterministically on CPU. This is a synthetic audit benchmark with no clinical deployment or treatment decisions.
