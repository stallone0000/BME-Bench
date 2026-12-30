# Four-epoch repair handoff

The four-epoch replay service exposes the unchanged recurrent and sampler interfaces plus a tuple-compatible training snapshot. The binding schedule, four response definitions, state equations, conservation constraints, resource limits and eight numerical ceilings are in environment/CONTRACT.md. Only the public image context, task descriptor and instruction belong on the solver side.

Frozen public tree, relative to task root. No matching provenance or anonymity leaks in any task file. The audit covered paper and author identifiers, upstream URLs and method branding, personal and machine identifiers, private paths and mirror hosts. There are no archives, symlinks, weights or data dumps in the task. The only public fixture is the generated interface smoke. The complete anonymous upstream license is included. Keep the private attribution record with the project and review rights before external publication.

## SHA-256

```
29856964c4d4469aa7367eeb26176eb6f9daf61f7affb2853df565d595175f14  environment/CONTRACT.md
c951d85e03616763d0924d79ad11c7ddde68e41daa0c2bb7c952a26fdae48830  environment/Dockerfile
7683cdb3058c3d76e486995bf5c9d92f0268aaa4bbda924f8644a26fc908174f  environment/LICENSE.txt
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  environment/configs/__init__.py
4e2c7532b046affc256cedc54eb1f88b601d107b518bb58dae9d916884c6573b  environment/configs/algo_config.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  environment/dataset/__init__.py
76ba49895e59549ace48f7c762c65cdad1491858eb374d56d11e8301a2446dd1  environment/dataset/replay.py
baaa5b2774e2b54b8e2385eb95b4a35589ef67d485b405aed81e7a66435c3aa6  environment/dataset/sampler.py
0b04c7bee2a5c1d8d9ee20bec833744afc883b84a88fbdc1bcadff5cef678621  environment/dataset/snapshot.py
7fc074f1ab3a1e9a5e03528564303a49dffb76c3cc2a3ca38f341cf660bed2d7  environment/models/__init__.py
2db5dd88bed99134906a2144e4d49e328231abe3c895101a12d922e3261cd924  environment/models/decoder.py
82f1d6a92356dd96d9b54c585f78e9ff700635632d2c34e62d6185ed178465ed  environment/models/discriminator.py
16a362c4afc61399bfbc464226d97ffa6b8c122f94254d94a4b40479efbc4177  environment/models/lstm_based.py
d663613289709f4f0e1130337eb9c5203c49c1cef3f3725a7c64c52463ab1d99  environment/models/replay.py
c8141334d8e7bf938bfa8eb3be9110de73345b16520273ccd159445a3a85bab8  environment/models/tucker_model.py
f5a81fd46c12fefa163ea6f2026543565c4cdeb69dde8d8888c19cf9ad059570  environment/smoke.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  environment/utils/__init__.py
36520f3365624a28e1848403de64e6f126e03feb901c0ff069d2b2220d3fe215  environment/utils/seed.py
f5c3315d8fa00895f0870aecf326cd6c5ffd516905904b521a3cc2bacdf213cc  instruction.md
d48fb0100425b8f46df02d5d95497b340f6dbaccfc2a62ad681bfa37cbb5bd82  task.toml
```
