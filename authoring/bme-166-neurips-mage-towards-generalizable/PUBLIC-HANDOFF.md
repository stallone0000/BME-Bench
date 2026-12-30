# Streaming scalp recorder

The public build contains the frozen CPU instrument, measurement contract and a one-call interface smoke check. The receiver must preserve observed potentials and per-lead energy while restoring each four-second epoch before the next arrives. The contract specifies electrode responses, active reference, persistent states, transmission order and noise, integrity and resource requirements, and the five fidelity measures. Each measure has four recording ceilings, a pooled ceiling and a worst-period ceiling.

The manifest covers the task instructions, configuration and entire build context. The numeric state file contains raw arrays. Its layout lists tensor keys, shapes and dtypes. The image includes no scored examples, private verifier or reference receiver.

```text
5f6628d2d2e3e1a1a70549e1a00a1b3fb157bd671a057894ef12bf6bcaee4e4b  instruction.md
29d2729a0fa1a8db8989a11df0eb8b7cbd982703cb4e2b4b303532f78e52258a  task.toml
d8dcc22702e24812dd66fd4308c1fd317378a97caa0358d170d43dd5d1f81ecb  environment/CONTRACT.md
547613d6f3b91ddef72308db3841255682178cb6f145da3e39b260083cf5c7bf  environment/Dockerfile
241afdeba32abf57c40679be3b02ca4efd31fbea3006984f832b7594fad7ebcd  environment/backbone.py
ad609d166928635e2ced3bbdb6c3bd61727ebe259adf1bd5a2a269763e84ac37  environment/frozen.bin
08abdd24d5df5f426cd3d0d69ac0c8972e4705b7d7fbef4d7cf6a3d6c6f7b6fd  environment/instrument.py
091bb5c6d55247cf5ea81960b7732bad9d0690f593ad4b5ad2dda3d8b1295c12  environment/layout.json
fab6c0c6c64c117741f47e55e110263ddf2cc756c7340e5df0d0053522fc444a  environment/smoke.py
```
