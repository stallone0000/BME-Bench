# Anonymous public handoff

The SHA-256 inventory below covers all 10 public files, with paths relative to the task root. Harbor 0.28.0 loaded the configuration and test layout. The CPU image includes a single shape smoke fixture. No compose template or external data is required.

I checked all 16 files in the task tree including the solution and verifier for paper identifiers, author names, venue, repository references, machine and user names, shared paths, and mirror strings. Zero matches or provenance leaks were found. All files are plain text. The private citation and license are held separately.

```text
57f09f3b29fa24f5e4d58bedff7a91613ea4448f377509a86b0195f2e7b70a28  environment/CONTRACT.md
504201c215a09f644a54582e83ec820c61239526b1c6e897be5f0ed5e0cc99a3  environment/Dockerfile
15aee4d7e13b3834fa48e8c336fd6d3c9b19547912d6f38a5a147ebd43443e34  environment/EchoViewAggregator.py
76d9ab52ddfd8d676b322665d02cd44b469f9de6d36fcbdb62b7aca64d149544  environment/layers.py
dd302b5cdf286240b8a9cbe3e049d6d951c3841b1635142d8096b28ba53218b0  environment/pipeline.py
0db91b192509729de1464617bb13eeb1c7b27d1230863a403b81b62fe5e3b013  environment/processing.py
b3531b8eccc59ad8d804f34a92548997883a9b83b29ffacdf22c61daa32f7bd6  environment/smoke.py
2d79b6024d7ba9c22c2057d20e9bcee1da900171da5bd4679654b671f1aa26e6  environment/worker.py
46feea1d40a1b89039a4a63c243463df87606f760dc8e00c23979cd37e77856d  instruction.md
7ba07569c9e88bc839a4af2f1e4ec5ddbd65d8b68b8de87f6b223d91dea13e8e  task.toml
```
