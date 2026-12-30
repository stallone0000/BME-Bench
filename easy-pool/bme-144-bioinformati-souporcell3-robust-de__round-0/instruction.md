A pooled single-cell RNA experiment needs a donor panel for a second capture from the same individuals. No reference genotypes are available. Sparse expression, related donors and droplets containing two cells can make a convincing pooled fit lose entire donors.

Complete the discovery and readout modules in `/workspace/cluster.py` and `/workspace/consensus.py`. Infer donor profiles, assign reliability to discovery droplets and decide which profiles to preserve during the compiled engine's update. From its resulting evidence, report diploid allele dosages and a probability distribution over individual donors and donor pairs for each new droplet.

Read `/workspace/CONTRACT.md` for the assay, interfaces and scoring rules. Keep the engine and adapter unchanged. The verifier runs both modules separately and scores the integrated system. Work offline and deterministically on CPU. Run `python3 smoke.py` in `/workspace` to check the interface. The smoke fixture has no accuracy test.
