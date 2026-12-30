Implement a structural variant caller for two parents and two children in the supplied C++ sequence graph engine. The family has long reads covering breakpoint junctions and a second assay reporting copy depth in two haplotype bins. The assays share local phase labels that can switch along a chromosome. Deletions and duplications also affect which molecules enter the read set.

Read `/workspace/CONTRACT.md`. Implement both extension methods below the marker in `src/graph.cpp`. Return four parental paths, their transmission to the children, genotype probabilities and conditional pairwise phase probabilities. Preserve the supplied graph implementation, driver, headers and build. Your submission is the edited workspace.

Run `./build.sh && python3 smoke.py` for a minimal interface check. Evaluation uses held-out family blocks and requires all accuracy, calibration, inheritance and execution checks to pass. The computation must be deterministic, offline and CPU-only.
