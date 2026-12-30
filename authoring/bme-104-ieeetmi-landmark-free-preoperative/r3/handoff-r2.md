# Public handoff for Round 2

The ten public inputs below are relative to the task root. The environment is offline ARM64 with two CPUs and no GPU reservation. The public image contains the fixed operators, sequence adapter, two estimator stubs, contract and a small wiring check. The check does not execute an estimator or generate a graded sequence. The contract specifies the two exposure times, midpoint target, causal mechanical response, swept volume constraints, returned arrays and pooled, regime and sequence ceilings. Regime assignments, seeds, controls and validation results stay private.

A text and path review of the public inputs found no names of people, institution, publication, repository, mirror, private machine or account. All task files are regular text or empty. The verifier and reference are outside the Docker build context. The full private manifest is in `r2/freeze.sha256`.

```text
5ab824849fe6cb96c6053cdd30ec3373f34267c0f90c36fb1ad7ab73def24887  environment/CONTRACT.md
4d30225e989f924fbd69269c1536ca304cff4e6cac2c778a72de4d3ed86c1d2f  environment/Dockerfile
8fdbcb58ff65e8b1bc41deee9f9cc00bd6d448196abd60f735bbbaf897a77aa8  environment/engine.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  environment/models/__init__.py
1891c5c3da9891d7fb1989eadad197bae1b1d6cc3ac99086d1baa2f550977c7f  environment/models/deform.py
b6e4dfe98d196232d11443121afc73c9a9a2df3174ae5ba9fe4fe3a26829eda4  environment/models/matching.py
ca9d2f14c2cfa4a15fa5394a29f3288cf962a7e112813489df6c82c7bad33574  environment/models/operators.py
4239fbc31ef61e074c570a243fbf1db360341c55d9ea9cf177a6bb4b5c4bc2af  environment/smoke.py
d26bf6200679279925008d541d5df4ad8cc6658fc11006bc6da94613be34b5d1  instruction.md
8fe9649df9a4dbe3a353b7b6bd4badf06ee8a29420b6f5ce0654d89d13d2fe83  task.toml
```
