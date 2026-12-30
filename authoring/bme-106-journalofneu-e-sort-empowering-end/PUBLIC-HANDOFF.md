# Public handoff

SHA-256 over complete file bytes. Paths relative to the task root.

All task files, including tests, solution, license, parameters and relative paths, passed the anonymity audit. Zero paper, author, venue, DOI, repository, preprint, personal account, host, group, shared storage or mirror identifiers found. No symlinks or archives. GPLv3 license preserved unchanged. One artificial interface smoke.

~~~text
ff33f20ba27ca21287d15f3c2746ee2db28e167fd925aef1e9bef4728c91c046  instruction.md
d595650ae411a464c238964f46defc0df66dfb91b46be08ea339fa71f0968e8a  task.toml
aaf1a1b605adf833dace8c8783b46ca377c76b18ce8c73b94561443e4cdfab6e  environment/CONTRACT.md
ea997d8c8358f59cec4211918757c098a005a85a8e061f16a89d7e066cda5849  environment/Dockerfile
d2e4933a3e578c37cf0369ed21daf40baf6bfd9157e19646326f95c25cfe8665  environment/LICENSE
dfe8d6fbf7439c3006a40c69df11e73df91825c35de0bff2891895c6794f6a5c  environment/dataset.py
e8a3938e3148c23a70da02944c6baac36b77ec147892e311ad1c800376b20765  environment/model.py
db1438263489f629bc7f522ae65f12d89f31babcb464331c8c691c6c3ec2af32  environment/smoke.py
78294c9c3853e6dc0e10166cc251275c377fa97e1d573410ae135df55d7fe06c  environment/source.json
f8c82cadd8ab8862a1e8c852c4cd5ba757aee78d49e29ec4df4b687d2909ac49  environment/utils.py
~~~

The repair changed only solution/readout within the task. All ten public hashes were rechecked against the original manifest and all five private verifier files matched b-controls/freeze.sha256. The full task tree passed the identifying-string scan again.

Role B subsequently disabled internet access in task.toml and refreshed its hash above.

For the B1 repair, Role B replaced both exception stubs below the edit markers with deterministic no-signal outputs and refreshed the two module hashes. The protected prefixes and verifier remain unchanged.
