# Public handoff

The repair preserves the CPU-only ARM64 image, root account, fixed modules and single interface smoke batch. Only the contract changed among the public files. The task tree contains 16 regular UTF-8 text files and no symlinks or archives. The content and relative paths passed the Day-1 audit for publication identifiers, author and venue names, repository URLs, user and host identities, internal paths, groups and mirrors. The verifier and oracle stay outside the build context.

## SHA-256 inventory

Run `sha256sum -c` on the following lines from the task directory.

```
b5f4be9669727eb889461a827c32a01752fe9c27f9b30e3fe0dcd33e63536383  environment/CONTRACT.md
ea8f7fac1647c580b82823b7349ccfbf67ac6699920bcaf1d439e76fb12b14f0  environment/Dockerfile
508a77d2e7b51d98adeed32648ad124b7b30241a8e70b2e72c99f92d8e5874d1  environment/LICENSE
6c05292e38f483494a3ae71011e2324d8fae82e81ba276629eca1c2ce7e45eed  environment/ecg_data.py
5a572b1ba3a64d501aafa6c43b4c2860f0b25c9791b6583e9993d61c7f85000b  environment/ecg_loss.py
452f86d635752edf9fe8b6ca4f152a1c8ec21d889e2822ad65443c2883f2a58b  environment/reader.py
b5214d84d2ae5ce259899c1662ad6b631587faed63f80a90ebba1b8e21d7dc10  environment/smoke.py
163d3c25575e024143ea1ddb52e9c3e1a1770527a575b2542565ab2cc23f7f66  environment/stream.py
008b646148a2be18fe961cdf29ce02e3aea6658d74fa8850cda375cdc5ef4789  instruction.md
7ba07569c9e88bc839a4af2f1e4ec5ddbd65d8b68b8de87f6b223d91dea13e8e  task.toml
```
