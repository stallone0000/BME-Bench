# Restricted provenance and attribution

Bingxin Lu, Samuel Winnall, William Cross & Chris P. Barnes (2025). Cell-cycle dependent DNA repair and replication unifies patterns of chromosome instability. Nature Communications 16, 3033. https://doi.org/10.1038/s41467-025-58245-z

The supplied paper.pdf and paper.txt are the 25-page January 4, 2024 preprint https://doi.org/10.1101/2024.01.03.574048. Section, equation and figure references below follow that text. The journal citation follows the pinned README. The read-only upstream-repo link points to https://github.com/ucl-cssb/cin_sv at abf15184551167449d3770e5d84dd2122c090fbc (HEAD verified). Keep the adjacent original MIT LICENSE with this distribution. Include the full notice when exporting source outside the anonymous evaluation.

| Full-text grounding | Upstream implementation | Scope |
|---|---|---|
| §2 Fig. 1a–c, §4 Graph representation of the genome, pp. 15–16 | src/breakpoint.hpp, src/adjacency.hpp get_adjacency_ID, src/path.hpp update_path_by_adj, src/genome.hpp get_connected_breakpoint, set_path_type, get_derivative_genome | Alternating oriented intervals and junctions, inclusive ends, parallel edges of short circles, centromere spans and telomere status. Trimmed and adapted into the grader-linked C++ path engine. |
| §4 Stochastic cell-cycle model, pp. 13–14, G1 and S/G2 | src/cell.hpp g1, sphase_g2, src/genome.hpp add_new_breakpoint, repair_dsb, duplicate_path_fusion | Condition on the repaired G1 graph. Complete circles duplicate independently. Free ends fuse to reversed sisters. |
| §2 Figs. 2–4, §4 M phase, Fig. 3 one-cycle experiments | src/cell.hpp mitosis, distribute_path_random, find_centromeric_intervals, segregate_polycentric, split_new_path_2centro | Acentric random inheritance, simple dicentric rupture between centromeres, reciprocal gain/loss. Finite weighted support for rupture. No fragmentation after rupture, WGD or selection. |
| §4 summary statistics and overlap weighting p.15 | src/genome.hpp calculate_segment_cn, get_cn_bin, src/cell.hpp write_cn_bin, data/hg38_size.tsv | Haplotype-resolved dosage integrated over measurement windows on autosomal geometry. |
| §4 Eqs. (1)–(5) | src/cell.hpp get_arm_tcn/get_surv_prob, src/clone.hpp update_cell_growth, grow_with_dsb | Exponential oncogenic score, growth and relative fitness. Outside the conditional lineage, no survival ascertainment. |
| §2 validation of parameter inference and Fig. 6, §4 generation and analysis, ABC SMC pp. 16–17 | src/sim_sv.cpp, src/clone.hpp get_pga/get_bp_freq, script/abc/abc_smc_{sim,real,util}.jl | Paper varies DSB load, unrepaired fraction and WGD and predicts fusions and ecDNA. Here infer realized inheritance given a graph instead of population parameters. Window noise, uncertain phase and proper scoring are benchmark extensions. |

The paper excludes telomeric and centromeric breaks, assumes faithful replication outside fusion, and cautions against applying this model to HRD or replication-error signatures. No patient data, sequence design, intervention or clinical decision is involved. Only synthetic arm rearrangements and dosage measurements are used.

## Round 1 scope

The pinned source and attribution are unchanged. The engine still uses alternating directed interval and adjacency walks. The lineage follows the repeated S/G2 and M phases in src/cell.hpp (sphase_g2 around lines 1035–1100, mitosis around 1200, distribute_path_random and segregate_polycentric) and src/genome.hpp (get_derivative_genome, duplicate_path_fusion, get_cn_bin). The three retained generations are conditional on no additional damage, selection, or repair. A broken centromeric derivative fuses with its reversed copy at the next replication. An originally linear acentric becomes a doubled complete or circular product after the first replication and subsequently segregates as intact doubled units. Each original G1 circle initially replicates as single units.

Round 1 uses synthetic autosome lengths and centromere placements, not measured reference coordinates. The fixed rupture percentages at later cycles, weighted first cut, three-library observation model, background term, phase transition, unknown library order and scoring are benchmark extensions. No empirical validation of the assay noise model is claimed. The problem is retrospective inference on simulated copy profiles only.

## Round 2 scope

The pin and private license remain unchanged. The active source retains the oriented interval walk in path.hpp, including how the same two breakpoint IDs can share both an interval and a closing junction. S/G2 duplication of incomplete versus intact paths follows src/cell.hpp lines 1034–1080 and src/genome.hpp duplicate_path_fusion. Acentric inheritance and polycentric splitting are grounded in src/cell.hpp distribute_path_random, mitosis and segregate_polycentric. Segment counts and windows follow the reference intervals as in src/genome.hpp get_cn_bin.

The idealized preference for prior folds within a quarter of the arm length, healing after a repeat rupture, probe design, exact pooled counts, noisy libraries and scoring rules are benchmark extensions. Those parameters are synthetic and have no claimed empirical calibration. Markers are abstract coordinates on an existing graph. No sequence information, laboratory procedure, patient data or clinical use is involved. Division-normalized retained dosage expresses the fraction of all possible descendant copies on the retained branch. The physical budget comes from faithful replication and reciprocal partition at each division.

## Round 2 repair verification

The three links still resolve to the prefetched artifacts named by seed_spec.json. The repository HEAD was rechecked at abf15184551167449d3770e5d84dd2122c090fbc. The driver and graph header are unchanged. The four additional evaluation regimes vary rupture location, total-depth uncertainty, phase-switch uncertainty and late-library precision in the same synthetic model. These are benchmark stress tests. No empirical estimate or biological protocol is implied. Conditioning inference on order and bounding the dense working set do not change the physical model or the observation law.
