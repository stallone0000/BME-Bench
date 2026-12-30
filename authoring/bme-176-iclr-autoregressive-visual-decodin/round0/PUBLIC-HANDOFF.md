# Public handoff

13 public files. Paths are relative to the task root. SHA-256 covers the delivered bytes, including the raw numeric calibration.

Inspected all 21 task files and relative paths, including solution, verifier and binary payload. Zero provenance or anonymity leaks found. The weight file has only a NumPy header and 76,049 float32 parameters. No archives, symlinks or external dependencies are bundled. One public interface smoke. CPU only.

The private source mapping, controls and run logs stay outside the task.

~~~text
182c0a89aa5411659bbb829d151109c1170abb81dc07d2ce2ddc323b76e1541d  environment/CONTRACT.md
c951d85e03616763d0924d79ad11c7ddde68e41daa0c2bb7c952a26fdae48830  environment/Dockerfile
95516395256416c11b2b92d62074d4d8e6f5bc746967edeb19f1c530bfa75b47  environment/calibration.py
554b392e438db27f058b3a376477f6e80bb23b30f0ce75a070f50100a1c4a76a  environment/instrument.npy
8ec0c56522143d68fa82a43698c688b5b43a0c04a83e095cb1315718c72fd017  environment/inverse.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  environment/models/__init__.py
710cfa2100e5bf4aafb10c809039ea1f909d7b0fa8774b5b239d63b3a1911cec  environment/models/basic_var.py
04ed526e1d573ffc0098a0350b7cf3483cd5f6c7162b63a54ac8c9d3daa85cc9  environment/models/helpers.py
c1b94939db202090836bb00e28b654926daa86dfc899b6ee03b05a27365192ce  environment/models/quant.py
5b07d2e91e7f0f97b3b544768b6b4b11eef548bf5289789932255a6cabf081e9  environment/models/var_eeg.py
18d0220060f350404bc80c6b0dfb9b470b695d107c5177862b9938639ebaa068  environment/smoke.py
fa5b8edf568bc5e0c2303e82d5f6886d34523d128132dd08d9279fec29fe3e95  instruction.md
29d2729a0fa1a8db8989a11df0eb8b7cbd982703cb4e2b4b303532f78e52258a  task.toml
~~~
