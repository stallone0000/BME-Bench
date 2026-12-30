# Public file integrity

The nine public files have these SHA-256 digests relative to the task root.

```text
5c2314b8975ab51bc96944d7de10a8704979086ea23eea8cc36afae6c534fe42  environment/CONTRACT.md
0e247641d89895a8aaa485926c6311520ff8463e3ca04f3f185426ca263601f6  environment/Dockerfile
ac2ab6f4a9f28fc68f045e4dab66ff7ab9577e76497511e3f1838e3914c18299  environment/LICENSE.md
98374b32b306db5aea577b8dea0465ea351410645d6249fa64394c6654f43e58  environment/consistency.py
66497bb510f47244af94b97cdd2726d2a397b86173bbb8269e6e16e018b9c365  environment/inheritance.py
fab801664a79c329d3edf5476e48b6885256a8e101bce03ce6f8361a298457e4  environment/panel.py
8eb5a8b7fa1cf707c186c56fa34a230bd2c536f610eb6aeeece6b02e4f9ad230  environment/smoke.py
c072eaa2d43714f68b661350576e41483214076d01770469c782f3c60cc67e48  instruction.md
eecd2a94bbec2be59664cb82b5c2a3d8fa20b23efea596026f13e7ec1dff138c  task.toml
```

The offline ARM64 image contains the unmodified pedigree operators, protected driver, license terms, contract and one shape and probability smoke check in the workspace. The task uses two CPUs and zero GPUs. The interface and the two editable boundaries remain in place. Use the current contract for the phase, evidence, resource and scoring rules.

The task tree contains no identifiers for the study, authors, repository, account, host or mirror. The build context contains no private inputs, calibration data, tests, solution, controls, symlinks or bytecode. Workspace file hashes were checked inside the image.
