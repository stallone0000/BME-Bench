# Public handoff for Round 1

Build the environment from the local ARM64 physics and robotics base. The workspace contains the masked navigation system, editable guidance and action modules, a written evaluation contract and a single interface smoke test. The exercise is a simulated endoscopic forecasting problem. The only added measurements are pre-drive pulses and independent jig center traces.

The contract specifies the sensor frames, observation boundary, optional sensor hook, replay and integration checks, operating limits, six scores and all pooled and fixture ceilings. The workspace contains no solution, simulator, scoring samples, reference results, paths to internal resources or source identifiers. The instruction and task metadata are included in the inventory.

SHA-256 digests relative to the task root follow.

```text
852759ebd609d2f56dd9d172eb2be2c9600412a6b52a7dc7f624eb4c2648c56f  environment/CONTRACT.md
47c2e2384cee1ccda7eebb77411ff798c8cbfa0445481b43d2d406f7016699ad  environment/Dockerfile
1839607a1b642992f617fc355968c4c1a70d802ef20f6f6e9288749bfabfb67a  environment/collate.py
d67e8e9cbb5c1acf783962ded67a74bbae4cae30a35229bc58df03c744286b01  environment/direction_map.py
fac8b01008c93cf916ea321f08f003ae1f4f4a1317dd097556cbbe47f47ae9c1  environment/evaluator.py
85f4fcc4eae1bd1159236aa430e5c7aadeaec781d18121ece728abf090a64f54  environment/guidance.py
14ea8e023bbd89b6116440896bf23c03f473a10973b8b49f895b5f7cf41c460b  environment/guidance_extrapolation.py
bcb80e7a8fc6c901d2382dfeee6d6447addbfb3193c73d83a5cbdfd3f6ad1e4f  environment/model.py
bfc7ca168a879b157111fd2d41e61aba02420c4a5e1979ed6da64e6a9d65a888  environment/smoke.py
dfccec0f9766dfc1afad520c88454ce3abe443cff3d20e6cd1cf3ee861db1549  environment/stream.py
b0882ff949ba84bb61025fbc754bd6efc1002bb87d9e064f353690fbcec9bfd7  instruction.md
2e4f0814480b0732bac87821327d98d45c169dba4d5af44488b2df48efc25964  task.toml
```
