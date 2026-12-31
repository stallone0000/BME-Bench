# Round 0 trajectory replay

The archived starter matches the current public model file. From the authoring directory, set `t` to the absolute task root and `j` to the trial ending in `bme-221-neurips-thd-bar-topology__gWcuE4x` under `synth/harbor-jobs/bme-sol-bme-221-neurips-thd-bar--r0-a1-1798695950`. Run `python3 r1/recover.py` with those variables exported. It replays both recorded apply_patch edits verbatim in order, requiring one exact match for every hunk. The final source is installed in full by `run.sh r0_winner dev`.

| SHA-256 | Artifact |
|---|---|
| 051b860b1560818cde66de88716d211b0882ca7123188f3587413e0832a912fa | agent/trajectory.json |
| eaea9242c70f1750928e467477207792c3bb3f430201d5e5a457bfc18c76450b | starter |
| 702f0cd05db1089d773f1bc769be99999ba1a40880e989a4b170d0c4c3581e8a | recovered module |
