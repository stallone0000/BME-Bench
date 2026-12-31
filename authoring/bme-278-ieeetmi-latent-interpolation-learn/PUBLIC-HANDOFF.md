# Public handoff

The public surface is the full build context plus the task description and manifest. The ARM64 imaging base runs on CPU only. No external downloads or compose override are needed.

Reviewed the visible source and scanned the full task tree, including raw filter bytes, for source identifiers, personal and host names, infrastructure paths and mirror names. Zero provenance or anonymity leaks found. The standard license text and required MIT attribution remain. No packaged archives, hidden cases or solutions are in the build context.

## SHA-256 from task root

```text
616a2f7a13e48d2e5680f58926453ff795ff064dfd647b78a0e90ed7a171309a  environment/CONTRACT.md
7cfa09a8bac114cc1406b6b44487a162c988fed60f828f6c89f78db7a380a524  environment/Dockerfile
252f895e7986a231ab5c31694c35041f774fcfd88d5967661603f76fb1890a4d  environment/LICENSE
fb365508b0c98561f7040c56ce6f99d1cb9047ece68f4748c98a731cbfd86b65  environment/filters.bin
b7e62fd5696d1d5aefe74a1c90e681a56d50d759abf850451074bcb9a7b91d8c  environment/general.py
e8a78644fdd23f1aa28941098fc9cdc741ced5ddf735735219133a8c8d5526d6  environment/models.py
aacfe26884e26552a75542fb9d25d7441559dd8e039429e4788b76be54b8f06f  environment/prior.py
d78bf0d347bc827de4f814bcf187bbc7d3fb8a85a3e5a3155e1663661afd5fef  environment/sampler.py
0b68c02b33faec93827b317fa5f33403ac2dfab03b9c72cffb5ff9d4f8f150c4  environment/smoke.py
7dc1e66958d759688528f22816bf3c2f2271a7d2a1705aac2dea9e7517c9ab54  instruction.md
4a9e0ece82e86521fadd2ab1e600d8aa91e9fa7107a3fe425eec3bd86903a598  task.toml
```
