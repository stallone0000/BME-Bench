# Round 2 public handoff

The public task is a CPU-only longitudinal MRI and target coverage audit. The fixed pipeline commits two equal-volume masks before follow-up registration. The contract specifies the rotation pivot, acquisition order, signal response, displacement conventions, scoring masks, all 25 accuracy ceilings and per-pair safeguards. The public smoke test checks one small interface example.

The content and path audit covers the full task tree. It found no source identifiers, personal accounts, host paths, mirror addresses, archives or links. The Apache license is retained intact. The SHA-256 manifest below covers every solver-visible file, relative to the task root.

```text
5928225cf41675faf2867fdc103d9e80a7d96ec46f945a900e2f1631d965b6aa  environment/CONTRACT.md
2bcdc62fa90fd72dc2cd2abf08c1713ee645d50829d6374c5e8fd827c388874c  environment/Dockerfile
778e720649002fe9b97f074d094b26e386a09b4fe5cf1c6faca6d7f86ef66c6a  environment/LICENCE
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  environment/evaluation/__init__.py
cee21a17ca958d9fd6e9e159b5027a0ab97de576fe40f723fdecf191fbf1ea55  environment/evaluation/evaluate.py
ca3aed164936847016e240a9e8d6021d35e17572e5a399a2c0e215261d0e711c  environment/evaluation/metrics.py
19329b112fcb527835eb8ad9420c9aea3584795147fd47147df687d68cb7f749  environment/pipeline.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  environment/preprocessing/__init__.py
86eed9d965cc64965a8dbec6e518f7a91de4433b4489e2b2eb5795f69ee77897  environment/preprocessing/norm_ss_coregistration.py
8f1f42a01527b8cff44977a43558dd0e215f03f5f54d9ef87ff5f657cbd7f379  environment/smoke.py
1b67cb8e76a19b8ad24e866e092915c67c1114bfd5f504faacf613b8d2bcc13c  instruction.md
f8186fe71c27d06cebb1fafa76994831cb7c9064417084d3b48dcbbac3ae8814  task.toml
```
