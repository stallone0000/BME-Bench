# Public handoff

Paths are relative to the task root. SHA-256 covers all supplied public files including the build context. Checked text contents and names across the entire task tree for paper and author identifiers, repository links, host and user strings, restricted paths and mirrors. No provenance or anonymity leaks found. No archives, symlinks or binary payloads in the task. No GPU reservation. The image exposes only the contract, frozen context, decoder and one smoke fixture in the working directory.

```text
3faa0d647b2d2451fad1d6ab8c1769ffa7ecda503ce281654762c1417050bad2  environment/CONTRACT.md
5e64917366e16b80dc628941cb452510534a279feb69cae58b5aba977172d1b1  environment/Dockerfile
7b1d896a08107c1051aaa54a29985c570ae3a233c8a03210f30f8fecc4d0b3c6  environment/context.py
5779238f89fe01ecc2dbda9588fa18eba242dfcc1d78ba558bd5ebb90e7e59fb  environment/decoder.py
e01d3dfa3dc1598177f39b14c4ee7f444792f6dab28cb560bbc6e29cda6c35ac  environment/smoke.py
4b37f8629b90d17a6e9b87a3582dcbfafa8cbd587f13d64a7042aec51cd794a3  instruction.md
dce9a65f796a3136de66a5f5b167bd2312d34f6d031fc09986bd08e11d2dbfc6  task.toml
```
