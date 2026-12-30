# Public handoff

Public surface verified for the CPU image. All 11 public files are listed below. SHA-256 is computed over raw bytes relative to the task root. The handoff includes one interface-only smoke test. No tests or solution material is copied by the Dockerfile.

The full 17-file task tree passed a byte scan and source review for paper and author identifiers, venue, repository or mirror links, personal and infrastructure identifiers, host paths and provenance. No matches or provenance leaks were found. The sole binary contains raw numeric model state without archive headers, filenames or metadata. No task symlinks or bundled archives. Private evidence stays in the authoring directory.

```text
af2a90d4dc0a22ecfaa37026291b91f29fb4a4c97477596debc13473e1ddee59  environment/CONTRACT.md
499fcd91c0ca41d76c81950031321e66c43c75b9a08da5f4681300d99615f15a  environment/Dockerfile
e19e20a67e485982d704d978bde45602a3cbb358a13710bc6d9fb74f4f12dd30  environment/calibration.bin
411090ffd67d2ff4191e8d7bc2b470718d0ab1bdab6cd934e3522363c56f7079  environment/extractors.py
24da274f19187943942e1cbf97c95ad13f26778731fcba84b0f31906dc6d9b65  environment/heads.py
3c71c7504f7abe10548f9c2a3480a78789c1c992fc64988d1d5ab35d373e333e  environment/model.py
1f2efe5c8ab6a71a84fccd498ef8bfeeae06b9fae8b78becc90aee02dccd3524  environment/pipeline.py
6f400ff7e79f5d15ee52a7bb050529d8e68ecd841e19c186d7a2cdeca6293540  environment/residual.py
2771be048594df9b4476142edce55b2e900332725d3f1c1e712769c3a6b2fdb6  environment/smoke.py
91fc17735f8ec72c80df7857d1b37d7a039f3ee6f882b262b8debc2fc78a5910  instruction.md
43189550c071660a6d1e0caa770dab5450273c5a9b2fb9660518b52653c2fdc2  task.toml
```
