# Public handoff for round 1

Use instruction.md, task.toml and environment/ for independent review. The contract defines the clock and gain conventions for surviving EEG traces, packet calibration, hard invariants, and pooled and per-regime scoring. The smoke test checks only shapes and finiteness. Use the contract as the authority for this revision.

The complete public set is below. All task files were scanned as text and public files reviewed for provenance, host identifiers, personal accounts and mirror URLs. No matching leaks found. No archives or symlinks are shipped. The externally assigned task directory name is excluded from file contents and hashes. The CPU image includes one interface smoke test. The image build context contains only the four environment files. The verifier and solution remain separate.

## SHA-256 from task root

```
fb688cff038e649e37d7867e456d4d51c8a682274a10f04cd09e4ed30b78c8b2  environment/CONTRACT.md
96e1de8bcb415c9d3195cafa2254befdaf806821fb0ad848372186e7bf020d0b  environment/Dockerfile
602abb9d2d4dce39d77fbc726c38de996f2a0845efb8c7c3aa929284eff48068  environment/recorder.py
3a60d3df5536ba86991c2ee118916bd81581e381fd9e004dbc4adb2d88517999  environment/smoke.py
aa888d2190fa33186fcef0cb099f8d126ddf84b45fcd355be790c11cdfdc85a6  instruction.md
503e082f63d80d74409f1f55f3f5a07a859594d8e65f979885b4088d0869f27e  task.toml
```
