# Public handoff

SHA-256 covers every file in environment plus instruction.md and task.toml relative to the task root. The complete task tree passed the source, identity, path and mirror scan. No provenance or anonymity leaks were found. The CPU image has one interface smoke fixture and contains no hidden tests, oracle, archives, symlinks or Compose override. The contract and verifier agree on both sets of limits.

```text
39b0a6087a8e3be64c990cac4b2b81c7c8efead2cba36b13aeca1021a4217288  environment/CONTRACT.md
d7c7911a5a913011bdf6687deb03aa210ec0fde6798bac4c11fdd966dfd585b5  environment/Dockerfile
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  environment/models/__init__.py
216c115b2b2c2cdce81177d4d909c757025a03cbb7fb8f56553b95e9a52e14c2  environment/models/lku2d.py
bfae249c152bfc264fc15f4707ecafb6e8baba9aca70f39d33cff016d6a4cc39  environment/smoke.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  environment/solver/__init__.py
1180cf7a38c321f30d7f4fe0ae5d2889b93dba822f22831e3b66b960435f6731  environment/solver/diffeo.py
b319c0ae34859e378cd833039ce5224cad65152baeeda7ce5d208c6e78e0414c  environment/solver/sampling.py
9f3b28690592e0ca97a09aee3e9742893809d855b3807d2db4e269bb98183745  environment/solver/utils.py
90bf3b2ffa88ccc9688c96601776b78114e0944b24d81f1aa5c15155fe73b077  instruction.md
dce9a65f796a3136de66a5f5b167bd2312d34f6d031fc09986bd08e11d2dbfc6  task.toml
```
