# Public handoff

SHA-256 paths are relative to the task root. The inventory covers all files in the image build context and both public root files. The binary is a flat float32 tensor stream. No archives, symlinks or serialized metadata are shipped.

The full task tree passed the identifier scan for article title, individual authors, venue, publication identifiers, repository links, commit, personal and host names, group, shared paths and mirror strings. The collective project attribution required by the license remains in NOTICE. No paper citation or individual attribution is visible. There is one schema-only smoke case. The image build context excludes the verifier, solution and private files.

```text
735a0fdffd58e93ce3641508f80f95643eb8b0acb1b752d4098e123c0ecb1c3c  instruction.md
c2a0c0288b47509c264859eace43bc17ad2c984e3a8dde86db19f77748d65abd  task.toml
9859fbf6ee749df6dbb7150e4d717b54f3a82a1b430dba3238cf1a82e9ea65b3  environment/CONTRACT.md
98873c17177b87a07a42fa02a61669b8f83b387b9cc42326bc3a9a4df3861979  environment/Dockerfile
c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4  environment/LICENSE
9f111e67e8066040cd75cd8a65acb54e18a11c0e5f7b68a355e5de6ca9cd77ba  environment/NOTICE
2be4b80414ea48270c2d9255cfa77c543309a74fb35c1fd3f6e772aa9a2fb3a0  environment/losses.py
c9a5f9c5c76c96387178256693aa4ea92e50e60ddb1e451666f022c1df837f04  environment/model.py
1d250cad459bf1f08626b9e60c921fbea1b1b25ab5c130df1fd2cd4006af7c86  environment/normalization.py
8db53c24f6c2d3864730312f460aa7c527f48d07f5dae413a284833b75b2fde2  environment/smoke.py
b010d70df29abd2236dd562f6096b00c08dd46d9d96134bac2da84f9eeb9cddc  environment/weights.f32
```
