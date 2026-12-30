# Streaming findings review, Round 1

Public files are listed below relative to the task root. Build the environment directory on Linux ARM64. Only the supplied CPU package, contract and one deterministic interface example are in the build context. There are no weights, records, private workloads or external dependencies to download.

The contract covers the two package entry points, the within-batch visibility boundary, state carried by the service, scoring law, exact audit checks and all six pooled and individual ceilings. Each call commits one batch. The standalone example only checks interface sanity.

The public surface was reviewed for publication, source, account, host and mirror identifiers. The supplied MIT copyright and permission notice remains intact in LICENSE.

## SHA-256

```
8266739c2263cfe43460c377abfff010d30fb14d2562f5bff0f9b9fc1f153e7c  instruction.md
d48fb0100425b8f46df02d5d95497b340f6dbaccfc2a62ad681bfa37cbb5bd82  task.toml
61e954eea70396ec02fd5bcf99764b46bf5003f66625ed85c4d1c998efa0ca20  environment/CONTRACT.md
ecd81e5e73428fdadf5980aab9e872340cbb5dc26ab4f2d4634076807fdf96db  environment/Dockerfile
edd8dbccaf506f80f17c21bc152c0d798076c607222458baa43cd663a4ae09a0  environment/LICENSE
440a1b84424d50b6d29ae7087b9d19f92eebfc30de9a2fb2008379d6f479190b  environment/reader.py
ebe74c1653838eacb025387d4867f1d6315ffd9bf2a06de49e5f42f47ccbcbb3  environment/relation.py
3ea9d1b1b8098e79c3a5ffb47cb8400be06471e4786fa7aa3db25c53e1061afa  environment/rewards.py
9e8c35a128dff02424df53e82855bafc684279daa88458ad60f51276e8c1a9ad  environment/smoke.py
82a02b5e96f756c0c343df88d37d7ff44705fd45e342e7c1231669f7e24401ca  environment/utils.py
```
