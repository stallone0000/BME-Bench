# Public handoff

The workspace contains the calibrated motion decoder, geometry and scoring routines, the submission contract and one clean interface check. The task runs offline on two CPU cores. The public contract defines the paired readouts, packet changes, missing samples, score aggregation, continuous orientation requirement and subprocess limits. The only submission entry point is the posterior in modules.py.

The release scan found no identifying metadata or archives under the benchmark schema. The MIT notice retains the required copyright handle.

SHA-256 digests relative to the task root follow.

```text
60f840f5122f1c5fa249f509ed48fdcbb277c12df27ab59b6895b0c9a1bb504c  environment/CONTRACT.md
ab2440f739b73457835d474877277fa6a46738e614a7b64ea02946028ed8a763  environment/Dockerfile
1cdf37e7768d1d7a04a1b1e22dd75a852821b92617f35a899fc2e649264420db  environment/LICENSE
7cdbc71720c4e6b545514f46744c0c92fffee13e237644d58a9efed07d9807e6  environment/graph.py
cf2bc037d73d6852991d1e6aa8f2e07594a1d9934556517847a64b6b5f372684  environment/measures.py
2e592fe66b85991d1522fee095ffada12b4bdfe87f08f1ba4eeee045b9360db2  environment/modules.py
f495e267ee573849166f9a36ed9e8c41aed53a9ed06c825bb25124e29c6dffa8  environment/smoke.py
0f25b4f95621048ab78669e13548e6bd3a8052899d3528496e7e41d444457fc1  instruction.md
4dfbeab78f709012bcb4d51454f8620352108e3ba00ffe680b569fd241eaec97  task.toml
```
