# Round 1 public handoff

The following SHA-256 manifest covers every file in the public build context and both root documents. Paths are relative to the task directory. One noiseless interface check ships with the calibration modules. The contract specifies a single scan-to-calibration interface, six acquisition regimes, 84 scans and 35 score ceilings. Use the contract and scanner modules for independent verification. The supplied engine and worker remain fixed.

The full task tree passed a text and filename scan and manual review for paper identity, author and venue strings, publication identifiers, upstream links, personal or host identifiers, internal paths, groups and mirrors. No provenance or anonymity leaks were found. All files are plain text. There are no archives or symlinks in the task.

```text
81138d2b9d2bc3f61fc4784dc05527ab8512ece888151a124fd0da0b3a458a13  environment/CONTRACT.md
7cfa09a8bac114cc1406b6b44487a162c988fed60f828f6c89f78db7a380a524  environment/Dockerfile
a02e2eacede7fb525eea4879fad0eaa187c384c8594532180798cce16241742b  environment/datasets.py
485b26567aeba7a1e2e196139663a1733db8926b7bd5ba0ef0b92fefcb935397  environment/engine.py
c3fa78df01d0afefd06d37323966013a820d89ebe5b9413a54951dd5da6f80d2  environment/grogify.py
2e850917466b1ba1061387e5b4f32dc0900135675912cd4e4ac4d9b301460c7e  environment/smoke.py
f9b2270c80c06bc1970c0213ac8898289615e6e32310f760d51f824b19134c5a  environment/worker.py
94ab41354e5e5d7d9f7b79f6c9fe8f2cb275ab2f175117e3707f789ef3ba7614  instruction.md
4a9e0ece82e86521fadd2ab1e600d8aa91e9fa7107a3fe425eec3bd86903a598  task.toml
```
