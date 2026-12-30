# Provenance Record (PRIVATE — Authoring Only; NEVER copy into `tasks/`)

## Paper Citation
- **Title**: ScisTree2 enables large-scale inference of cell lineage trees and genotype calling using efficient local search
- **Authors**: Haotian Zhang, Yiming Zhang, Teng Gao, and Yufeng Wu
- **Venue**: *Genome Research*
- **Year**: 2025
- **DOI**: `10.1101/gr.280542.125`
- **Prefetched Manuals**:
  - `paper.pdf` / `paper.txt` (ScisTree v1.2.2 User Manual, linked via `seed_spec.json`)
  - `upstream-repo/src/ScisTree2-UserManual.pdf` (ScisTree2 v2.2.1.0 User Manual, July 30, 2025)

## Official Upstream Repository
- **URL**: `https://github.com/yufengwudcs/scistree2`
- **Pinned Commit SHA**: `a11dd47149e14ae585a20d0f19aad323605efa26`
- **Local Read-Only Symlink**: `authoring/bme-153-genomeresear-scistree2-enables-lar/upstream-repo`

## Paper Formulations / Algorithms ↔ Upstream Repo Files ↔ Anonymized Task Workspace Mapping

| Paper / Method Component | Upstream Repo Files | Anonymized Task Workspace Files | Role in Task |
|---|---|---|---|
| Rooted Infinite-Sites Maximum Likelihood Objective $\ell(T) = \sum_s [\sum_c \log p_{s,c} + \max(0, \max_{v \in T} Q(s,v))]$ | `src/ScistPerfPhyImp.{hpp,cpp}` (`ScistPerfPhyProbOnTree`, `ScistPerfPhyMLE`), `scistree2/scistree.py` (`evaluate`) | `environment/src/CltPerfPhyImp.{hpp,cpp}`, `environment/clt_infer/engine.py` | Preserved directly on hot path; defines exact IS likelihood and mutation placement |
| Fast $O(m n^2)$ 1-rSPR Local Search DP Tables (`tblQ`, `tblM0`, `tblM0a`, `tblM1`, `tblM2`), Branch-and-Bound Regraft Pruning (`CalcMaxQBoundPrunedSTGen`, `FindBestRegraftNoRec`), Ancestral SPR (`CalcMaxQForSPRAncesImp`), Multi-SPR Batch Search (`FindOpt2Multi`), and Fast Subtree Re-rooting (`ScistFastRerootLocalSearch`) | `src/ScistLocalSearch.{hpp,cpp}` | `environment/src/CltLocalSearch.{hpp,cpp}` | Core fast rSPR + B&B + ancestral SPR + rerooting stripped to NNI fallback stub in starter; solver must implement full native C++ engine directly in `src/` (and fix ancestral SPR DP bug in `CalcMaxQForSPRAncesImp`) |
| Fast NNI Local Search Baseline (`-q`) | `src/ScistLocalSearch.{hpp,cpp}` (`ScistFastNNILocalSearch`) | `environment/src/CltLocalSearch.{hpp,cpp}` (`CltFastNNILocalSearch`) | Retained in starter so starter builds and runs NJ/NNI out of the box |
| Zero-Rooted Neighbor-Joining Initialization & Expected Pairwise Distance | `src/ScistGenotype.{hpp,cpp}`, `src/TreeBuilder.{h,cpp}`, `src/RerootTreeUtils.{h,cpp}`, `src/MarginalTree.{h,cpp}` | `environment/src/CltGenotype.{hpp,cpp}`, `environment/src/TreeBuilder.{h,cpp}`, `environment/src/RerootTreeUtils.{h,cpp}`, `environment/src/MarginalTree.{h,cpp}` | Preserved directly; solver extends missing-data-aware distance normalization and `-i` custom initial tree loading |
| Core Phylogenetic Tree & Matrix Data Structures | `src/BinaryMatrix.{h,cpp}`, `src/BioSequenceMatrix.{h,cpp}`, `src/GenotypeMatrix.{h,cpp}`, `src/PhylogenyTreeBasic.{h,cpp}`, `src/PhylogenyTree.{h,cpp}`, `src/RBT.{h,cpp}`, `src/UnWeightedGraph.{h,cpp}`, `src/Utils*.{h,cpp}`, `src/ScistPerfPhyUtils.{hpp,cpp}` | `environment/src/*` (same names; `ScistPerfPhyUtils` -> `CltPerfPhyUtils`) | Preserved directly on C++ build & execution path (comments/banners anonymized) |
| Legacy Doublet & Error-Rate Inference Modules | `src/ScistDoublet.{hpp,cpp}`, `src/ScistErrRateInf.{hpp,cpp}`, `src/main.cpp` | `environment/src/CltDoublet.{hpp,cpp}`, `environment/src/CltErrRateInf.{hpp,cpp}`, `environment/src/main.cpp` | Preserved in C++ tree; CLI extended to support `-r`/`-u`/`-i` flags and clean output |
| Single-Cell Read-Count Genotype Probability Model (ADO + Sequencing Error) | `scistree2/probability.py`, `scistree2/reader.py` | `environment/clt_infer/probability.py`, `environment/clt_infer/reader.py` | Starter retains original naive fixed-ADO Binomial GATK model; solver must upgrade to coupled EM per-cell ADO + Beta-Binomial overdispersion + subclonal allelic balance + per-site FP/artifact LRT + exact tree-coupled diploid doublet decomposition |
| Phylogenetic Tree Representation, Newick I/O, Mutation Ordering & Accuracy Metrics (`ancestor_descendant_error`, `different_lineage_error`) | `scistree2/node.py`, `scistree2/tree.py`, `scistree2/treeutils.py`, `scistree2/metric.py`, `scistree2/scistree.py` | `environment/clt_infer/node.py`, `tree.py`, `treeutils.py`, `metric.py`, `engine.py`, `cli.py` | Preserved and sanitized (removed `pptree` requirement and personal filesystem path `/home/haz19024/...`) |
