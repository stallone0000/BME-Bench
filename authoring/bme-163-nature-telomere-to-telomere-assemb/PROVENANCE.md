# Provenance Record — `bme-163-nature-telomere-to-telomere-assemb`

> PRIVATE AUTHORING RECORD — DO NOT COPY INTO `tasks/bme-163-nature-telomere-to-telomere-assemb/`.

## Citation & Source Metadata
- **Title**: Telomere-to-telomere assembly using HERRO-corrected Nanopore Simplex reads (bioRxiv preprint title: *Telomere-to-telomere phased genome assembly using error-corrected Simplex nanopore reads*)
- **Prefetched preprint authors**: Dominik Stanojević, Dehui Lin, Paola Florez de Sessions, Mile Šikić
- **Venue**: Nature (2026); bioRxiv preprint posted May 21, 2024
- **Publication Year**: 2026
- **DOI**: `10.1038/s41586-026-10563-y` (preprint DOI `10.1101/2024.05.18.594796`)
- **Paper URL**: `https://www.biorxiv.org/content/biorxiv/early/2024/05/21/2024.05.18.594796.full.pdf`
- **Official Upstream Repository**: `https://github.com/lbcb-sci/herro`
- **Pinned Commit SHA**: `c4d47a28d7e98aaa6bfc3f08c0e2b7be4be434af`
- **Subdomain**: `T05_CSB` (`Theme 5: Systems, Computational and Synthetic Biology`)
- **Stack**: `compbio-gpu` (`bmebench-base-compbio-gpu:arm64`)

## Paper Sections / Equations / Algorithms ↔ Upstream Repo Files Mapping

| Paper Section / Figure / Table / Equation | Core Biomedical Engineering Mechanism | Upstream Repo File(s) & Symbols |
|---|---|---|
| **Methods — Data preprocessing** (adapter/length/quality filtering, 2-bit read storage) | Compact 2-bit read encoding, forward & reverse-complement subsequence decoding, minimum-length read filtering (`>= window_size`) | `src/haec_io.rs`: `HAECRecord`, `HAECSeq`, `encode`, `decode`, `get_sequence`, `get_subseq`, `get_rc_subseq`, `bytes_to_u32` |
| **Methods — Feature generation** (all-vs-all PAF alignment, keeping first optimal overlap per pair) | PAF parsing (`qname, qlen, qstart, qend, strand, tname, tlen, tstart, tend, cg:Z:...`), self-overlap rejection, first-alignment deduplication | `src/overlaps.rs`: `Strand`, `Overlap`, `Alignment`, `parse_paf`, `rfind_tab` |
| **Methods — Feature generation** & **Discussion** (CIGAR normalization, homopolymer/repeat indel ambiguity, long-indel >30 bp rejection) | CIGAR parsing (`CigarOp`, `CigarIter`), orientation/strand CIGAR reversal (`get_proper_cigar`), homopolymer/repeat indel left-alignment (`fix_cigar`), window-level indel filtering (`overlap_window_filter`) | `src/aligners.rs`: `CigarOp`, `CigarIter`, `get_proper_cigar`, `fix_cigar`; `src/features.rs`: `overlap_window_filter` |
| **Methods — Feature generation** (non-overlapping `W=4096` bp target windows, edge thresholds, CIGAR slicing across windows) | Partitioning pairwise alignments into non-overlapping target windows with exact `tstart`/`qstart`/`qend` and CIGAR start/end byte indices and op offsets, boundary insertion lookahead | `src/windowing.rs`: `OverlapWindow`, `extract_windows`, `get_last_cigar_op` |
| **Methods — Feature generation** & **Fig. 1** (stacked pairwise base & quality tensors `B, Q`, strand-specific 11-token encoding `{A,C,G,T,*}` fwd + `{a,c,g,t,#}` rev + `.`, gap `*`, supported candidate positions) | MSA-style `max_ins` column expansion across overlapping reads, strand-aware base/quality pileup matrix assembly, alignment-accuracy sorting, two-pass haplotype-concordance read ranking (`ratios` score `(n/(n+d))*ln(n+d+1)`), all-gap column pruning, supported-position extraction (`SupportedPos`) | `src/features.rs`: `extract_features`, `get_max_ins_for_window`, `get_features_for_window`, `get_features_for_ol_window`, `write_ol_window_features`, `write_target_for_window`, `calculate_accuracy`, `get_supported`, `SupportedPos` |
| **Methods — Model architecture & Model training (displayed loss, lines 1271–1287)**, **Fig. 1**, **Extended Data Fig. 2** (`L = CE(Y_b, b) + BCE(Y_i, 1_{h1 != h2})`, dual base + informative-position heads, strand-encoded `BASES_MAP` & normalized quality `[-1, 1]`) | Collating variable-length window pileups into `[B, L, R]` tensors, 12-token strand-aware encoding (`BASES_MAP`), Phred quality normalization (`QUAL_SCALE`, `QUAL_OFFSET`), GPU batched multi-site inference resolving haplotype/paralog linkage across supported positions to emit base probabilities `Y_b` and informative-position probabilities `Y_i` | `src/inference.rs`: `BASES_MAP`, `QUAL_SCALE`, `QUAL_OFFSET`, `collate`, `get_target_indices`, `prepare_examples`, `inference_worker` (adapted to offline deterministic PyTorch-CUDA execution on GB10 since pretrained HG002 weights are external downloads and `tch 0.17` targets libtorch 2.4 rather than the base image's PyTorch 2.14.1+cu130) |
| **Methods — Consensus**, **Table 1** (5 error classes: mismatch, non-hp ins/del, hp ins/del), **Table 2** (switch & Hamming phasing errors), **Extended Data Fig. 1** | Combining supported-position predictions with unsupported-position consensus (strand-aware tie-breaking), stitching consecutive valid windows, discarding windows with `< 2` alignments and splitting reads (`>id:0`, `>id:1`, ...) | `src/consensus.rs`: `ConsensusWindow`, `consensus`, `BASES_UPPER`, `BASES_UPPER_COUNTER`; `src/lib.rs`: `write_sequence` |

## Upstream Adaptation & Anonymization Notes
- Core Rust modules (`haec_io.rs`, `aligners.rs`, `overlaps.rs`, `windowing.rs`, `features.rs`, `consensus.rs`, `lib.rs`, `main.rs`) are preserved as a pure-`std` zero-external-crate Cargo workspace (`longread_ec`) so the real Rust engine compiles offline on `linux/arm64` (`rustc 1.75.0`) without crates.io network access or libtorch ABI mismatch.
- Upstream comments, author names, URLs, and tool branding (`herro`/`HERRO`/`HAEC`) are anonymized into neutral biomedical engineering identifiers (`longread_ec`, `SeqRecord`, `PackedSeq`) inside `tasks/bme-163-nature-telomere-to-telomere-assemb/`.
- Real upstream algorithmic gaps/TODOs present in `c4d47a28` (`fix_cigar` uncalled with hardcoded `(tshift, qshift) = (0, 0)` in `features.rs`; `overlap_window_filter` `// TODO: Handle CIGAR offsets` with `l > 50` instead of `l > 30`; `get_supported` dividing by padded column count including `.`; naive pass-2 target-agreement Top-K truncation before haplotype phasing; unweighted strand-collapsed consensus in `consensus.rs`) plus the GPU multi-site haplotype-aware inference stage (`gpu_infer/infer.py`) form the coupled multi-stage engineering challenge.

## Repair audit

The local paper is the May 2024 preprint. The 2026 publication metadata and DOI above come from the seed. The read-only clone resolves to the pinned commit by `git rev-parse HEAD`. All three inputs are symlinks. The full license terms travel with the Rust engine, with the Exhibit A locator pointing to the in-container copy. The original notice is in `upstream-repo/LICENSE.txt`.

| Local paper text | Official source | Task execution |
|---|---|---|
| Lines 1212–1241, first alignment per pair and oriented segment tensors | `src/overlaps.rs::parse_paf`, `src/haec_io.rs`, `src/aligners.rs`, `src/windowing.rs::extract_windows`, `src/features.rs::extract_features` | `engine/src/seq_io.rs` retains the packing and decoding. `overlaps.rs` accepts each core endpoint in file order. `features.rs::extract_features_for_read` slices and filters normalized alignments. The benchmark extends the 30-read cap to the requested depth and permits partial edges. |
| Lines 1242–1287, across-site inference and joint classification | `src/inference.rs::collate`, `prepare_examples`, `get_target_indices`, `BASES_MAP` | `gpu_infer/infer.py` maps aligned symbols and Phred values to tensors and computes both outputs on CUDA. Density-weighted medoids, graph filtering, copy selection, window transitions and strand correction are benchmark-specific statistical substitutes for the trained classifier. The supplied weights and training loop are not required. |
| Lines 1314–1322, consensus and read splitting | `src/consensus.rs::consensus`, `src/lib.rs::write_sequence` | `infer_single_read_gpu` separates fragments before inference. `engine/src/consensus.rs::consensus_for_read` joins adjacent windows and `write_sequence` emits fragments. Ties are deterministic. |
| Lines 358–369 and 1390–1412, error and phasing evaluation | Correction output from `src/consensus.rs` | The benchmark uses known synthetic reference spans, edit counts, supported-site precision/recall, and adjacent unique allele calls. These measure read correction. Whole-genome assembly, clinical performance and the paper's training results are outside scope. |

The paper describes sequencing quality filters and the risk of erasing informative variation. It specifies no treatment or clinical safety protocol. The benchmark uses offline synthetic inputs and verifies read coverage, copy preservation and fragment integrity.
