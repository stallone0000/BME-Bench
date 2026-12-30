# Public handoff

CPU-only ARM64 task. The public boundary is instruction.md, task.toml and every regular file under environment. The image installs the inference core, fixed parameters, contract, license and one shape-only smoke example. There are no links into private sources. Tests, answers, calibration and control evidence remain outside the public boundary.

A case-insensitive whole-tree byte scan, including the frozen parameter file, found zero paper identifiers, citation or author strings, project names, source links, personal usernames, machine/group identifiers, shared paths or prohibited mirrors. The required MIT notice is preserved verbatim. No archive metadata or bytecode is shipped. The numerical limits in the contract agree with the grading table.

## SHA-256 relative to task root

```
022ca098194be585d2f857f9dfd8bd2a356e3188be9c7dcb8e04a738f223cd0d  environment/CONTRACT.md
6718bebb33e62f3a764bd0a4c889d096c9fc588430a35e9b83ad0d1f277da78d  environment/Dockerfile
f7decd8710087bae1d5913f793f80870e7128143b74b876c02081e6b8627b616  environment/LICENSE
7ad41e982de05b7df5618ccf714ec00982fd5c48f5682a90a47b6fdb2e72fdac  environment/engine.py
a72d3aeea618cfe807a06b258bdf7ed77c6b42af550a0a1fac2bae31da937051  environment/network.py
45037e9e1f37ea23d911e9678a3b7dae77537518600a7afe3d7ecb2463b41e4d  environment/smoke.py
8664230ce696942e01a30f0482c36532660b39b9c80d05f7f4ab8e17c7a7d210  environment/weights.bin
770fa6f287bf3dca8b092b9be5e46febfb8de9880e6bb20cadba9ca253df84ac  instruction.md
7ba07569c9e88bc839a4af2f1e4ec5ddbd65d8b68b8de87f6b223d91dea13e8e  task.toml
```
