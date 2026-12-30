# Public handoff for Round 1

The public task consists of instruction.md, task.toml and the seven files in environment. The image includes a CPU inference library, frozen parameters, a license, a complete device and scoring contract and one shape check. The smoke example carries no quality thresholds.

The grader supplies one observation frame at a time. Reset, path replay, small-stream calibration, per-route scores and pooled scores are separate requirements. All numerical conventions and ceilings are in CONTRACT.md. Both translation and gap restoration use the supplied four-slot network. No network access or patient data is required.

The byte scan covered every regular file in the task including the raw parameters. No matches for the checked paper and repository identifiers, personal names, host paths or mirror strings were found. The original license is intact. The public files contain no links to private materials. The scoring table matches the 78 numerical ceilings in the development verifier.

## SHA-256 relative to the task root

```
064188ea53e607c986919c4f59c34e72d82e70a069652ed401538fbc8e8abee7  environment/CONTRACT.md
6718bebb33e62f3a764bd0a4c889d096c9fc588430a35e9b83ad0d1f277da78d  environment/Dockerfile
f7decd8710087bae1d5913f793f80870e7128143b74b876c02081e6b8627b616  environment/LICENSE
bfc9e039d6389ac96ecf9721e3960d7d68cf78de6b32e97e7a5fa0ac281cae13  environment/engine.py
a72d3aeea618cfe807a06b258bdf7ed77c6b42af550a0a1fac2bae31da937051  environment/network.py
fd2d2eb67d161e383d8539006717670615038f451209ba82c0386eb90cfa99d0  environment/smoke.py
8664230ce696942e01a30f0482c36532660b39b9c80d05f7f4ab8e17c7a7d210  environment/weights.bin
1d3164b08fbb781e67342be9af67132dfc0dfa156c23aa464971fa44b5b648c5  instruction.md
7ba07569c9e88bc839a4af2f1e4ec5ddbd65d8b68b8de87f6b223d91dea13e8e  task.toml
```
