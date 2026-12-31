# Public handoff

SHA-256 over literal file bytes, with paths relative to the task root. The manifest covers all environment files, instructions and Harbor configuration.

```text
76d91aca0ec5c8ecf8f6dc3f37b8d2dc62f5d14667eebc6ef79e914d398b5bc5  environment/CONTRACT.md
a1e4ac88a2ce43b6142198a72c460eab037c069bef5ff82c99bee5227eb10e30  environment/Dockerfile
eb839b706e4d7219842e96d7dc33285844abc794292602deb3498be7b699537c  environment/LICENSE
c4b0c2f7fc041750c88dde14e8352be2bce32552dc7268f82a5dcb179e27eb6c  environment/model.py
dd25a6425a0787778e329d4dbc2784e89a87cbe617746d48637643cf1afec3f0  environment/smoke.py
39c63d8dec96a15077741f445cbf5e80c05d51364dfc1444ff429a6e9efdd4ab  instruction.md
7ba07569c9e88bc839a4af2f1e4ec5ddbd65d8b68b8de87f6b223d91dea13e8e  task.toml
```

The full task tree was checked for paper and author identifiers, publication details, repository URLs, personal account and machine names, internal paths, groups and mirror references. Zero provenance or host-identity leaks found. The verbatim MIT copyright holder is distinct from the paper authors. No archives, external symlinks, hidden inputs, solutions or tests enter the image. The single smoke batch checks the interface only.
