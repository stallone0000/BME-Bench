# Round 2 public handoff

Build the environment on the local ARM64 physics and robotics base. The workspace provides the masked navigation loop, variable-length collation, goal and action modules, causal load interface and an idealized singleton smoke test. The simulated task combines prefix-only vision with independent calibration recordings and live wrist loading. The evaluator commits guidance before the first load and each action before the next load.

CONTRACT.md specifies the physical frames, time conventions, input availability, API, action replay, resource and motion bounds, integration tests, aggregation and six pooled and per-fixture score ceilings. The agent edits both named modules and may add helpers. The only public test is python3 smoke.py. It checks the interface without scoring.

The following SHA-256 inventory is relative to the task root.

```text
3fbe8653c538a3d33d10fc3604c065922d3ca1a16e2a8ce7c534bfa4d85ee831  environment/CONTRACT.md
47c2e2384cee1ccda7eebb77411ff798c8cbfa0445481b43d2d406f7016699ad  environment/Dockerfile
1839607a1b642992f617fc355968c4c1a70d802ef20f6f6e9288749bfabfb67a  environment/collate.py
d67e8e9cbb5c1acf783962ded67a74bbae4cae30a35229bc58df03c744286b01  environment/direction_map.py
d441bcd156bfcaaa214426fbfff4490576b33de2494cf2b3d03f2e34a18d772b  environment/evaluator.py
85f4fcc4eae1bd1159236aa430e5c7aadeaec781d18121ece728abf090a64f54  environment/guidance.py
14ea8e023bbd89b6116440896bf23c03f473a10973b8b49f895b5f7cf41c460b  environment/guidance_extrapolation.py
bcb80e7a8fc6c901d2382dfeee6d6447addbfb3193c73d83a5cbdfd3f6ad1e4f  environment/model.py
00d73423cd7323e3e302e96fd5a669d7067ddd03652d0e3ecc6f207b5c222f49  environment/smoke.py
4685f589bc1ca7b5fc1a436fdb207052538f21c41bdcec309a1d8c200652ed66  environment/stream.py
7a012175e4953b80d5d8e50b17d7b82c3b846b569e8eeb87fdfe8c4d10e1e39c  instruction.md
2e4f0814480b0732bac87821327d98d45c169dba4d5af44488b2df48efc25964  task.toml
```
