# Public handoff for regional response reconstruction

All public files are listed below relative to the task root. Recheck with sha256sum from that directory.

```text
03b5b84d7eb092a2f4460bdf4edc6d13eb6d5255716d87d921934e4aca06a908  environment/CONTRACT.md
1516f159a02df4daa8b6ebfa83e092305ee4fed16c5da50f79eb291ac7fcaeb6  environment/Dockerfile
f409329d4c4f880ecbea38bf36fa783882ee50d658c3b38ada74b63bb065f51a  environment/instrument.py
a79ed8a35fae36c5f03350f1ac80f4835011cf0f03f483e2b8286288e6de5e2d  environment/model.py
0558b3bd4b40286eea7ec6d500a949204d220f0d58960fc6c3731a1002368bef  environment/smoke.py
82cbb62e32b65bcadc8d93f6effca6abd6ee733ffe8c1fceba41e4a04d8ee83a  instruction.md
29d2729a0fa1a8db8989a11df0eb8b7cbd982703cb4e2b4b303532f78e52258a  task.toml
```

The public workspace contains the contract, the two method stubs, the fixed acquisition and imaging operators and one shape check. The contract covers cap reseating, run-specific tuning, network gain, directed drainage and the two sets of error limits. Use `python3 smoke.py` for interface feedback only.

The manifest validates under Harbor 0.28.0. The task uses two CPUs and no GPU or external downloads. The text and file audit found no embedded archives, symlinks, caches or identifying source or host information.
