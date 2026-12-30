# Public handoff

Hashes are relative to the task root. Scope is the complete build context plus instructions and task metadata.

~~~text
6e5a8bc95b15d35a24e74754849362016cfbc5b5f4c0e502625f70c5449449db  environment/CONTRACT.md
fd2aa5354b1e34c4417f65797b2f050b78b79a7b9e5ebe78c9837201c3caed20  environment/Dockerfile
bcc5d8e064b6c1ed6eff1d29b6e74955aba9144eeb104711c5e252c5b3e966fb  environment/bench.py
a333c108cf3cad3f66a5871e59c0d7b205482bf5c78401adc72604f1ee1b35a2  environment/instrument.py
0629ee3defdb1a53dd14e0b79f69e0fd2f7e56fce479847ebced83f4d51c8c68  environment/smoke.py
8f43ea7284597ee3b1251c56593c55f63065a952509c5f76ea0343ec28709983  environment/stripes.py
023d74c101e0275cfa6a579b10515fb791bfae611d907a6a8fc4c8af2a9e4ca1  instruction.md
29d2729a0fa1a8db8989a11df0eb8b7cbd982703cb4e2b4b303532f78e52258a  task.toml
~~~

The public files contain no paper identifiers, upstream name, authors, venue, host identity, private paths, mirrors or repository URLs. All are plain text. The build context contains a single small interface smoke case. The distribution retains the MIT notice outside that context in tests/NOTICE. No GPU reservation or additional package installation is needed.
