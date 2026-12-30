# Round 1 public handoff

The fixed C++ driver supplies partition calibrations, mate windows and family evidence. The public contract defines the capture model, locked-link invariant and six error measures, each with six local ceilings and one pooled ceiling. Review the current contract and source manifest for this round. Older verification reports cover a different input format.

CPU-only ARM64 build. The only example is a three-fragment interface check. The task text, metadata, build context and embedded source have been reviewed for publication identifiers, personal names, infrastructure labels, local paths and mirror references. No provenance or anonymity leaks were found. There are no packed assets or symlinks in the task. The solution and verifier are outside the build context.

## SHA-256 manifest

Paths are relative to the task root.

```text
15c1f96dff7d3e073521d0841c43acce4a0d636f08dc1b23fe225d7c7ed0ada4  instruction.md
eecd2a94bbec2be59664cb82b5c2a3d8fa20b23efea596026f13e7ec1dff138c  task.toml
5382bd117eb87e8f8aeaaa2f21fee0755de4303c1b09d0f2484268fcd9e76065  environment/CONTRACT.md
8d600d14efb59299c857a8613887b49448030f775de345d9dfc4b05b4eeb97d1  environment/Dockerfile
12abf498d488c49877db4bb2b9158d1db95b3660adfa504fd00ada47fe54e534  environment/LICENSE
9e59bb6b3ac27d7fbc1f536ca8edd2fb25804d57f75b7f0ce9db486e3eb66999  environment/Makefile
a479c2a0c03ffd69c69d500567422a39fca987ab45d92a165a35a80f089f5e3e  environment/smoke.py
afad3d03f99cf03aface78b02bda152ff6df895142f2ed074eb8843f87774185  environment/smoke.txt
f076ae44085b6157fcea38762d42a0e155ccd131344a7a37c73730c3debc1d27  environment/src/alignment_utils.cpp
b3bb56b202dfe2c9c43293b7886f2a2483a81a52826a97e40674d7c684d0faea  environment/src/alignment_utils.hpp
956af4901e373a71ff57d67bcf06860556b202a0b6c221a439a607593f7e5470  environment/src/constants.hpp
6d4dba91087721b0a5a8c6b2a3ccd5cfd115d00d62626c7432f9d3baa6140d54  environment/src/driver.cpp
8f5aaa704493677305fa1e5e8fbc95ff91ea3a70d54cf8b8fc88a49356f4fdd7  environment/src/kernel.hpp
100760b9e0bdc0fc169ae13322a60237cea18834a91808a98da1e7e3599b1cb3  environment/src/sequence_utils.cpp
aed547222f5e7fe60654c6338945cfc06f0bf2215f0597ab608f86136ba11432  environment/src/sequence_utils.hpp
204f648e84589e5595d7340cf4c0d85e1734d81bb20c885de1aa97743badbaa6  environment/src/sketch.cpp
b3de3d45d8c50f5f7ba8e0d115584dc9a085f1a7a2c97d8b38f40623f6627ea3  environment/src/sketch.hpp
5ab457dd0038384a90c6e9f73543c58ea7d9d7042da58a2fa364cef6108fa05e  environment/src/sketch_cache.cpp
b2a94b80d4fcc080633abe9bd4e83f6d8e0135f6a44423d74478373451736f04  environment/src/sketch_cache.hpp
75885fbfb312f0df5404e13148b4974412c5499c54cfcf7d8dd526bc45234e39  environment/src/sketch_value.hpp
```
