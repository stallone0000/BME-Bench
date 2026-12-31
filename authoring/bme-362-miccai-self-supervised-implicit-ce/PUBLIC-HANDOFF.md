# Public file freeze

SHA-256 over the exact bytes of every public file, with names relative to the task root. The solver receives the instruction and the CPU workspace. The workspace contains one schema smoke scan.

```
33e6182740e0b6278c1054b456e82f5622885571170109bcec6e6da3de47d178  environment/CONTRACT.md
2ddb260c4bb9371ed1e7a1a633de1e7f99f1bd1cc4961683b7dee5018b9bb53c  environment/Dockerfile
4408e2c89f33edfea5f93817af999bca22dc82fcba74fc5e373dfc037f5b100f  environment/interpolate.py
2a2431029856ebd72fe201323b5b1282c1e61b2cd926f9440f8108b27ef1829d  environment/modules.py
3a06c4bb61c9ca73417d4fcd27da5d4f1da3d7302247a80e598e9f24c491e3c7  environment/networks.py
d908e23e3fdb9803c09d496b62c5ac7c3ad27d28094467e88bcdb5ac40d70012  environment/smoke.py
298d90b0da6bb8eed41f62417b73802ac656aa1a28342ffe679a4623de832894  instruction.md
4a9e0ece82e86521fadd2ab1e600d8aa91e9fa7107a3fe425eec3bd86903a598  task.toml
```

Checked all 15 task files, including private solution and verifier sources. No paper or repository identifiers, author names, venue references, forbidden account or machine identifiers, private filesystem roots or mirrors in file contents. No archives, symlinks, runtime caches or copied scan data. The mandated external task directory name is outside the workspace. The Docker build context is environment only. No GPU slot or compose override. Private evidence and references stay in the authoring directory.
