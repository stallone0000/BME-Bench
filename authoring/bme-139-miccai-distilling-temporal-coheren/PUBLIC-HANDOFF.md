# Public file handoff (Round 1)

The manifest covers the complete environment, instruction, and task definition for Round 1. Paths are relative to `tasks/bme-139-miccai-distilling-temporal-coheren/`. All files are plain text. The visible tree (and all private task files) contains zero paper titles, authors, venues, identifiers, upstream URLs, internal identities, host paths, or mirrors (`0` regex matches across the entire task directory). There are no archives, symlinks, datasets, or checkpoints in the task.

Round 1 upgrades `instruction.md`, `environment/CONTRACT.md`, and `environment/src/engine.py` to a strictly causal intraoperative streaming TRUS calibration problem with 24-channel acoustic-envelope-gated single-frame adaptation (`deploy(images, teacher, features, w)`), non-rigid multi-compartment pelvic biomechanics (localized probe-tip indentation + periprostatic fascial sliding), 3D volumetric elevation speckle and evolving concave/bilobar prostate cross-section SDFs, probe-stationary ring-down clutter, abrupt mid-sweep acoustic shifts, flip-asymmetric error modes, Betti topological conservation (`beta_0 = 1, beta_1 = 0`), and 6-axis dual-lock pooled & per-regime ceilings across 12 clinical regimes (`12 x 8 = 96` cases + `12` causality audits = `122` mandatory checks). All other 10 public files (`Dockerfile`, `smoke.py`, `task.toml`, `pipeline.py`, `losses.py`, `util.py`, starter `train.py`, starter `ultrasound_flow.py`, and `__init__.py` files) remain byte-identical to Round 0.

The ARM64 image runs offline on CPU (`network_mode = "no-network"`, `2` CPUs, `4 GiB` RAM, `3 GiB` RSS watchdog, `600 s` timeout). The visible fixture (`smoke.py`) checks interface shapes and types only. No test or solution file enters the build context.

## SHA-256

```text
cba6f2ec98cc322b2acd48cecfaa4fc9b017e857a4736557094fe16a6a0476e7  environment/CONTRACT.md
ab1627c8b130588679a8097f210881f3845063c7cd109ed3e82de17bd30ecf95  environment/Dockerfile
17d37f3e17ae00f158d04ba8b06d8bc658465ed3d72c7a02e540afbd91f077f7  environment/smoke.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  environment/src/__init__.py
09ea04f6d22b466476c316f76b334fce1127fca7c1c0f41186dd29c7015865ca  environment/src/engine.py
2bc9ceebc5e07a5191aa205b115dca5c155c5f0e81603f64f035f642ca3d9100  environment/src/pipeline.py
295877402ee1cb3f52fa99bf8b937ab802b1951984217eecc192ef3cef75f51c  environment/src/train.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  environment/src/utils/__init__.py
e52ccea77e031f25fdad1a82aae1d41c6fd2eca65683756f687d85d8b59b10ff  environment/src/utils/losses.py
f7b24b48c13bce331048c9cc4025d5a61fe36d0289a511d7f23983bc169466fc  environment/src/utils/ultrasound_flow.py
08992cb17d742c0d7d11d0bf589508762bb08a9cb70404dc3af470d88b1355df  environment/src/utils/util.py
2edaa69ecb32c0999ffc728bb6fa00c30c253cc8227d706e964b5fac0b160635  instruction.md
130fdc5a91aa39df44b72fa93e4ac5cae87c7daccf8eb8335cf2704961a89565  task.toml
```
