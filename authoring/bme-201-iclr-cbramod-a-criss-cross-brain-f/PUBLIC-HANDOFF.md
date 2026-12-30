# Public handoff

The entire build context consists of the six files under environment. The instructions and task metadata are included below. Paths are relative to the task root.

~~~text
b8fa7af5f7e62cd334d23e7d67b1a172c7e81f6909517c0777728005261823e8  environment/CONTRACT.md
fd2aa5354b1e34c4417f65797b2f050b78b79a7b9e5ebe78c9837201c3caed20  environment/Dockerfile
9a54bf4ec23a2473b924c1b26efb03a354127dc3c878d2f9e6acf83b4f34081a  environment/bench.py
a333c108cf3cad3f66a5871e59c0d7b205482bf5c78401adc72604f1ee1b35a2  environment/instrument.py
57b5b0b4beeb660877512e0f8d4c8801df1bb2cfceda32fadd45e2d047b2a7e2  environment/smoke.py
8f43ea7284597ee3b1251c56593c55f63065a952509c5f76ea0343ec28709983  environment/stripes.py
76a94c2c64be3e13cff9efecc375bcaf3853e2bf5f7edb19b7537928fad10858  instruction.md
29d2729a0fa1a8db8989a11df0eb8b7cbd982703cb4e2b4b303532f78e52258a  task.toml
~~~

The contract specifies the frame clock, physical coordinates, permitted state, calibration calls, measurements, outputs, prefix normalization, comparisons and execution budget. The only public check is a single small interface call with arbitrary tensors. Run it with python3 smoke.py after implementing the extensions. The image uses two CPU cores and needs no downloads or accelerator. The distribution includes the license notice outside the build context in tests/NOTICE.
