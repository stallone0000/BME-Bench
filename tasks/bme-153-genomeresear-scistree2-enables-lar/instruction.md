# Single-cell lineage reconstruction and serial plasma monitoring

Build one offline system in `/workspace` that reconstructs a tumour from single-cell DNA reads and tracks its changing composition from limited plasma assays. The tree, genotype calls and doublet decisions become a permanent reference for every later measurement.

1. Complete the native C++ search engine in `src/`. Build `src/clt_engine` with Make. Support missing observations, rooted SPR including ancestral regrafts, subtree rerooting and certified infinite-sites likelihoods at up to 400 cells by 820 sites. The starter has NJ and NNI, with incomplete search modes.
2. Complete `python3 -m clt_infer.cli --input reads.npz --output atlas --threads 2 --seed 7`. Use the native search in the inference path. Return `tree.nwk`, `genotypes.npy` and `doublets.json` under the output directory. Expect heterogeneous amplification, dropout, allelic imbalance, artifacts, rare clones and depth-matched doublets.
3. Complete `python3 -u -m clt_infer.monitor --input reads.npz --atlas atlas`. Track the index lesion in two plasma fractions containing DNA from a second, independently changing lesion. Lock one panel and allocate a finite stock of probes between the fractions over consecutive draws. Report the index influx before the next draw. Earlier reports constrain later burden estimates, including those at the end of the series. The starter implements the process interface and returns a uniform mixture.

Read `/workspace/CONTRACT.md` for all interfaces, physical constraints, metrics, thresholds and resource limits. The small public format check runs with `python3 /workspace/smoke/check_smoke.py`.
