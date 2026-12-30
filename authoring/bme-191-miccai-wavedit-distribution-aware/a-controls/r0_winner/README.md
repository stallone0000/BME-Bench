# Replayed submission

The archived Harbor job was bme-sol-bme-191-miccai-wavedit-d-r0-a1-1798611664, trial ending oFsnX3f. The original agent transcript contains the objective heredoc at item 13, a complete sampler snapshot at item 46, the replacement script at item 49 and the final two-hunk patch at item 68 (rollout ordinal 345). The reconstruction script is r1/recover.py under the authoring directory. No solver behavior or constants were changed.

The Docker replay used the original workspace and verifier. The result in records/r1/replay.json agrees with the archived 22 checks after excluding the two machine-dependent fields for elapsed time and memory. The control installer copies the two files into the new workspace unchanged. The parity and memory adaptation is a separate control.

SHA-256 hashes follow.

056cc65fc79bf7b791eb86f06aa07cc8221d9de2cf7d2de25f710ace6b015f4d  objective.py
c39a1093bd8c3a96820e6799f977e753ea20da1694bb2f6fd9738a261d921669  sampling.py
