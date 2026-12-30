# Public handoff

The public surface consists of the seven files below. Digests are SHA-256 relative to the task root. Only environment enters the Docker build. The image is CPU-only and the solver is given one two-region interface fixture.

I inspected the source, task metadata and instructions, and scanned all task files including tests and solution for publication identifiers, names, upstream hosts, user and machine identifiers, shared paths and prohibited mirrors. No provenance or anonymity leaks were found. All task files are plain text. There are no archive headers, hidden repository files, links or bytecode in the task.

```text
7cd22d316d9359e0cb8c032bce697249e90cf1cd6287d3d424f9675733719595  instruction.md
eecd2a94bbec2be59664cb82b5c2a3d8fa20b23efea596026f13e7ec1dff138c  task.toml
a7746de5fcf33c44cff8adc284409a4efe1d09f4ac533a271137572d938cc8fc  environment/CONTRACT.md
96710490ac03fec284480fa5480a3ed1f94bd59dc8ffbef162da8045758ea3d6  environment/Dockerfile
bde956414c77f83b7b6dbb0ce8e6e83c94dcc8a1fe7c567841ed68d129966a82  environment/column.py
8d9fd19dc91bf9887f612b12d5b40d3e3ae960c6a92e3481ba4ac1beacdfddf4  environment/network.py
6364447bf5b743a8ffa4e80ed064c860310f6fb283b57f1c215df5c0ccc8675b  environment/smoke.py
```
