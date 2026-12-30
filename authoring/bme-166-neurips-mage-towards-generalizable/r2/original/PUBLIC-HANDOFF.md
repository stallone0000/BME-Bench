# Round 1 public handoff

The task installs a CPU-only scalp recorder and one interface smoke check. Each call returns one four-second recording segment. The same instrument receives successive segments of a recording. A new instrument starts a new recording. The receiver signature and the installed model bytes are unchanged. The public contract defines the telemetry, state lifetime, recording integrity and all 25 quality ceilings. No solver, workload generator or verifier is installed in the workspace.

The inventory covers both task-level public files and every file in the build context. Paths are relative to the task root. The frozen data stream contains numeric tensor bytes. The separate JSON manifest records tensor keys, dtypes and dimensions. There are no training archives, optimizer records or external downloads. The task tree passed the identity, locator and archive scan.

```text
a6ec4d733c48aee76db5a64302004e16f15b2a016892e91582a3f450cd843ce6  instruction.md
29d2729a0fa1a8db8989a11df0eb8b7cbd982703cb4e2b4b303532f78e52258a  task.toml
e67462f38496922570e489534ba7e320d09bed44601124863123126fed2818d4  environment/CONTRACT.md
547613d6f3b91ddef72308db3841255682178cb6f145da3e39b260083cf5c7bf  environment/Dockerfile
241afdeba32abf57c40679be3b02ca4efd31fbea3006984f832b7594fad7ebcd  environment/backbone.py
ad609d166928635e2ced3bbdb6c3bd61727ebe259adf1bd5a2a269763e84ac37  environment/frozen.bin
08abdd24d5df5f426cd3d0d69ac0c8972e4705b7d7fbef4d7cf6a3d6c6f7b6fd  environment/instrument.py
091bb5c6d55247cf5ea81960b7732bad9d0690f593ad4b5ad2dda3d8b1295c12  environment/layout.json
ad15c00ec56d1c12de906dccbe1c0cbea779a8d3b69cfb63dce5a62cc1b6dd38  environment/smoke.py
```
