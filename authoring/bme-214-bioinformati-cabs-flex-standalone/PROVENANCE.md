# Private grounding

Chandran Nithin, Karol Wróblewski, Piotr Szukało, Ayomide Fasemire, Aleksander Kuriata, Mateusz Kurcinski, Andrzej Koliński, Sebastian Kmiecik. CABS-flex standalone 3: an open command-line platform for protein flexibility simulation, peptide structure modeling, and protein-peptide docking. Bioinformatics, 42(12), December 2026, btag876. DOI 10.1093/bioinformatics/btag876.

Read the supplied eight-page manuscript (paper.txt, lines 1–295 and linked PDF, https://arxiv.org/pdf/2606.24487v1.pdf). Bibliographic details from seed and checkout AGENTS.md. Official https://github.com/lcbio/cabsflex_standalone at 8c2b291bd8276fee1443a7d172bf0eadab759537 (verified HEAD). Original files linked, checkout read only. No B/C reports on entry.

## Mechanism map

The manuscript is a workflow paper with **no numbered equations, algorithm listings or numeric clinical safety criteria**. These are section to implementation correspondences, not claims of paper-specified thresholds.

* §§1–2 and Fig 1A. Near-native coarse-grained flexibility with adjustable distance restraints. CABS/core/cabs.py builds the sampler from CABS/data/data*.dat. CABS/analysis/restraints.py represents target distance, width and asymmetric weights. The benchmark starts at the sampled trajectory boundary. The generator uses near-native backbone phantoms with varying restraint bias. No sampling executable, peptide design, docking or all-atom rebuilding is required.
* §§2–4, Table 1 flexibility example, Fig 1A/B. CABS/core/job.py:901 aligns, FlexTask.score_results:2240–2251 calls CABS/analysis/cluster.py Clustering.cabs_clustering → calculate_distance_matrix and k_medoids → medoid Trajectory and cluster objects. CABS/core/trajectory.py:258–297 and CABS/utils/utils.py:335–386 supply weighted proper rigid least squares (center, SVD of weighted cross moment, determinant correction). We retain the weighted branch and full-chain template, and extend this representative selection path to weighted shared representatives. Ten representatives are the paper default, not a fixed experimental constraint.
* §§3–4, Fig 1B. CABS/core/trajectory.py:379–392 and CABS/core/job.py:1382–1390 use mean Euclidean excursion from the ensemble mean despite the RMSF label. CABS/analysis/cmap.py:60–127 and CABS/core/job.py:2348 compare distances strictly below threshold and aggregate contacts. The benchmark uses one Cα site per residue. The central dot product matrix adds correlated fluctuation to the local magnitude and map outputs.
* §5. Pseudo-dynamics, no physical clock, no inference of binding free energy or therapeutic efficacy. Reweighting, error normalizations, challenge regimes and thresholds are benchmark extensions. The paper gives illustrative workflows, no quantitative pass/fail benchmark.
* Coordinate-only excerpts from tests/inputs in the checkout are used privately as reference traces. Upstream pyproject.toml declares MIT. Extracted Python methods have no embedded copyright attribution. No Fortran code or associated license block copied.

## Extracted path and fixture lineage

| Repository path and inclusive lines | Task path | Adaptation |
| --- | --- | --- |
| CABS/utils/utils.py 335–386 | environment/utils.py | Retain ranges and weighted Kabsch SVD, narrow imports and type aliases |
| CABS/core/trajectory.py 77–100,258–290 | environment/trajectory.py | Retain template/headers/coordinates, weighted superposition and in-place coordinate update. Compact one-chain Atoms adapter |
| CABS/analysis/cmap.py 20–52,57–58,96–105,116–127 | environment/cmap.py | Retain chain indexing, distance broadcast and strict single-site threshold. Remove multisite branch and plotting |
| CABS/analysis/cluster.py 8–18,114–120 | environment/cluster.py | Retain trajectory binding and materialization from flat medoid indices and original headers. Replace randomized selection with required population interface |
| CABS/core/trajectory.py 379–392 | trajectory.py profiles extension | Generalize per-residue mean norm to state weights, add covariance. Method intentionally absent in starter |
| CABS/core/job.py 901,2240–2251,2348 | environment/pipeline.py | Compact driver for fitting, contacts and selected Trajectory construction, extended with reweighted summaries |

The five tests/*.xyz files contain columns 31–54 parsed as xyz from ATOM CA rows of upstream tests/inputs/*.pdb. The mapping for trace0 through trace4 in order is 1A2K chain A (124), 1D4T A (104), 1JBU L (54), 3BCI_ds A (25) and 5C2N_1 B (47). Only numeric triplets are retained. The grading trajectories are deterministic deformations, not measured dynamics or reproductions of a published figure. No external retrieval or network runtime. The extracted analysis path, rather than the full product, is the unit of fit.

## Round 1 additions

The serial separation is a benchmark-defined downstream use of the representative ensemble. Each step applies a saturating single-site occupancy law, removes the recovered material and carries the free conformers forward. The log activities enforce prescribed recoveries. Replica inventory, the two passes, the recovery fractions, the error metrics and their limits are engineering specifications for this benchmark. They do not originate in the upstream package or describe experimental measurements. The fitted trajectories and distance-restraint perturbations are still the inputs to the same extraction and profile path. The sampling indices carry no clock. The private audit compares each xyz triplet with the corresponding upstream CA record.

## Round 2 additions

The complete initial extraction map above still applies. The five numeric trace files were restored from the private Round 1 validation bank. Their coordinates are audited against every relevant CA row on the pinned checkout. The private generator uses graph Laplacian displacement modes of the reference, local bond-length corrections, signed distance penalties on nonlocal residue pairs, independently rotated and translated frames, and metered replica populations. All samples are simulated. No atom labels or source filenames enter the public image.

The pulse law, altered affinity of tagged material, reversible contact-dependent exchange and assay limits are benchmark design choices. They couple the contact maps to inventory and downstream structure without interpreting the sampling index as physical time. No experimental labeling rates or biochemical efficacy claims are made. The scored outputs remain weighted observed structures, Euclidean excursions, central fluctuation correlations and nonlocal contact occupancies along with process observables. The independent reconstruction and boundary checks extend the archived Round 1 verifier. A new independent Role B review is still needed.
