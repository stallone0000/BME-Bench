# Public file manifest

All public files are listed relative to the task root. The SHA-256 values cover the final build inputs. Run `sha256sum -c` on the fenced lines from that root.

```text
5a977a9d4fb5927e4bbd597211beca93235e8a71e0a3a1b56a6a0036cb0b99ac  environment/CONTRACT.md
e1efcacfb367ad1882bc54d8a1d42bb96c6ea412fb59672d4192cc479ea4fe50  environment/Dockerfile
841c634646b4292622aa56662f3c3ab98936ea5c8ce74a6cfc8f443a15522bc3  environment/bench.py
0c10bbd778858ada74a7e5d7bf07aa2e9ba680f4601745446b8da2b97617ab89  environment/calibration.npy
bdcb2b935f7fbe26b6d81baa363032a02623ed22af2ac5d268796ed3794d1e3a  environment/pulse.py
0fa2333d292b0debe9146e9738ce0edb8fb77082fcfbce84c11497ba025eaa50  environment/smoke.py
059fbc0d61cd2265993e009d46bbd98db9a185c0450fcb427c9120fd6fb0f755  environment/spatial.py
a2a0772641882e6d14ceb72e1a018b520b0b0eda251f950f42f461a03158899c  instruction.md
7ba07569c9e88bc839a4af2f1e4ec5ddbd65d8b68b8de87f6b223d91dea13e8e  task.toml
```

The entire task tree passed a case-insensitive byte scan including the flat float32 calibration. Manual review of the public text and source found zero paper identifiers, author credits, venue names, repository links, host or user identifiers, shared paths or domestic mirror addresses. No archives, symbolic links, cached bytecode or private provenance are in the task. The only public fixture is smoke.py. The Docker context contains no solution, controls, evaluation clips, generation code or private documentation. The CPU image uses the authorized base without extra packages or a GPU allocation.
