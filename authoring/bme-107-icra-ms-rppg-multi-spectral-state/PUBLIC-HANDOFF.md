# Public handoff

The public surface consists of the following 10 files. SHA-256 paths are relative to the task root.

```text
da5d72d46f29c255effd3c174de12c244784561ba2efcca180fa4b24dad0b8dc  environment/CONTRACT.md
4cfb0288f632c1e696cd0210f3081a2e041119fbcd282752418194854562bb90  environment/Dockerfile
a2d16c386a18fc6c88ce0ff9d4593082f74a041c96e92ca9e2d89731955f1e1c  environment/LICENSE
9d5f0c9946f411b1027d7b4ef3e5161258f82033e9432c67a287c2d9ca501ef5  environment/calibration.bin
008652bebe1384cabbc2f0913db486ab398433e3813060aba6bd51237b030eef  environment/loader.py
a71c10de3c344199ec853c1e2efce1cee99782b6f85f64b03a3ee3800c77d4c0  environment/reader.py
4e93b10b418ab03a696a98927dbf90bbd54b0512940c8b1974670c17b4df7149  environment/scan.py
8c8de271b9166ef8c091e401bbf8dd52a2bd34563c144fd5458467012c9fc865  environment/smoke.py
099c8da1e48f09f347905f5518f798b8a2ddac79d85df4b0663581c9540f27a9  instruction.md
697105c5126622e8c7670b4f596bb065daa1a7d690ff369e2b0c9921bdc65c0e  task.toml
```

The Docker context contains only the instrument, its numeric calibration, the full anonymous source license, a flat-field interface check and the contract. No hidden measurements, test code, controls, answers or attribution records enter the image. The CPU build needs no compose override.

The full task tree of 18 files passed the provenance and anonymity audit. The review covered the paper and author identifiers, publication venue, data and project names, repository links, local accounts, host information, paths, groups and mirrors. The binary is a headerless numeric tensor stream. Its printable strings were checked and all 376 entries verified against the original checkpoint. The source license is byte-identical to the original. No archives or symlinks occur in the task tree. Zero provenance or anonymity leaks were found.

The private handoff retains all citations, source mappings, control implementations, measurements and the hash audit. The matching verifier and solution live outside the build context.
