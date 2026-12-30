# Public handoff

SHA-256 with paths relative to the task root. The manifest covers every build-context file and both public task files. The sole fixture is smoke.py. No external assets or extra installs. Harbor 0.28.0 parsed the task with two CPUs, zero GPUs and the in-container verifier.

The public texts and sources were inspected and the entire task tree scanned for the paper and project identifiers, named authors, journal, bibliographic identifiers, repository URLs, local account and machine identifiers, storage paths, groups and mirror addresses. No such strings were found in file contents. There are no archives, links or generated binaries in the task tree. The externally assigned directory ID must stay outside the solver view. Keep the private attribution and original license with the full source package for redistribution.

```
3cd8ecbe3d28b273b4b0abd623a4cb9dff378e2e40d5c956f0c8c40806964d7f  environment/CONTRACT.md
216ad8457c072ffaf087e9b69fcb4204c96dfb240e2523f293bf243c3ca4b0bb  environment/Dockerfile
73ec1f58e9b6bef686bae5e296adbb70a2248680029268866eae08d7d91369ac  environment/bridge.py
8707b7135a5652e0359dbd264b3eeaf5f2eafc68d41ad544a41e447422a5cc11  environment/heritability.py
b1a6cf3ba4e980273220e0962e4a9ec76c1fe13e0b9f0102b0ff1eae64a86da4  environment/kinship.py
e44383d0c70211130fe60c34e35f6b92e0a882f0b20e91d8e45dfc5e86216cd5  environment/smoke.py
10a3e19e234dddf4ef63b4ab07ce19e618a1bfecb2679c5e157db120626d223d  instruction.md
eecd2a94bbec2be59664cb82b5c2a3d8fa20b23efea596026f13e7ec1dff138c  task.toml
```
