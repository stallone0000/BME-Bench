# Anonymous workspace handoff for Round 3

The public set consists of the two root files and every file in environment. Paths below are relative to the task root. The image uses the CPU path, with root preserved for Harbor. Only smoke.sh supplies public sample data. Keep tests and solution outside the build context. Give participants instruction.md and the workspace built from environment alone. Never mount authoring material or control code in participant sessions.

The contract is the complete specification for the three edits (`core/constitutive_models.h`, `core/mpm_rigid_contact.h`, `identify.cpp`). The local one-particle smoke checks output length and finiteness. It has no calibration examples from the scoring panel. The fixed API includes irreversible distortional strain softening (`peakStrain`), stick-slip axial shear yield contact, per-step tensile impulses, cumulative payout history, and two acquisition schedules (`phase` and three-state `bank`). All acceptance rules, including the six duration limits per error and the pooled limits, are in the contract. No network, GPU, additional downloads or installation are required.

All 43 task files including raw fixture bytes and relative names passed audit_public.py. Review found zero paper, author, venue, paper identifier, source URL, private path, account, host, group or mirror leaks. No archives or source symlinks occur in the task. The task directory identifier is assigned externally and must not be shown to participants. Preserve the accompanying UPSTREAM-LICENSE in the source distribution. This internal blinded workspace must not be distributed alone.

## SHA-256

```text
50342137e5a75410ff9584289553ae61eba78a4f26f21b696855c20a01ce0862  environment/CONTRACT.md
5c4365643c0d4d8cf95cfa5d522f0d8582f5b34fd4f6fb6bf2bff21abeafd745  environment/Dockerfile
4bbb9230864a94734f9acfe4a6e0c9d24547e5e70d92ab76cd90ac02bab6d58b  environment/api.h
22c399932b70aac8bef9d15cf38104fd41523286b3542e4dfe1c51c5f08556bc  environment/build.sh
a461c48e3fe330ac2892e7e57d1ee43379d1afec45917f68d936ddcaa747453b  environment/core/constitutive_models.h
0d2622a1c77eb1df796f7d83603c20d69960d8890a236b87fd27ae060378063a  environment/core/cuda_compat.h
6de571d15694cd0cf832d5112bf23615a3774003a7d42d9169c4d4e729faa8fa  environment/core/mat33.h
17b1987eaf9a049506b4269ee3020d51a41a1b22ec804737a9125e25b53af5c7  environment/core/math_helpers.h
eed75bd9829dfa45a9bb9bf90fa153ccc827087f10726b3984be5d25e9ed3c4a  environment/core/mpm_rigid_contact.h
67d7ef30466884295d1a9f35796d22437cbf4158c3e51ad2e396c8972414efa5  environment/core/preprocessor.h
8804a8b09eee2ef36439d89e72188cfaf5fffafb1ea671929892a876d4409fb1  environment/core/sdf.h
897bb6d3316f467982ea264833121d9baa03071ae696102b4ec30a46204a141c  environment/core/shape_functions.h
5abf3b9328896a273627fd9f817cd541fca6d0475cd7c1f6b77aca4c061f88ab  environment/core/transfer.h
5e43c12efcc72aa2c25edb58f6083a2251021757d95c775ad367e174514604a5  environment/core/vec3.h
fc5538c643dbb105ffe2a58fb2f2115c9032f6957acb6924cbdc742d2635220b  environment/driver.cpp
e0958d20ea9d90cb2346cbb37568953030d6d81da6dd1a028caf376df9ebdbe7  environment/engine.cpp
8738672885c0fc08f3086a897388c3cb76f62b2e2f3782a3734cacc0e356a49d  environment/identify.cpp
c62795ea89aad430d56790fe37012a2f1f7004467abf9f94a40f9131645b28cd  environment/observer.cpp
dbd256452f3958efe88c9359dc28a1cb9ce77155fb3c1029da5dd6ffa3680f9f  environment/operators.cpp
1a5cc723095f8f46784a4234651490e3c448c9284640bb3e6efe35f2ce506a59  environment/smoke.sh
910563bc4947ab55e36c83e63ab6b70fc9face9c894795f0cdfa3037a6055c08  instruction.md
2e4f0814480b0732bac87821327d98d45c169dba4d5af44488b2df48efc25964  task.toml
```
