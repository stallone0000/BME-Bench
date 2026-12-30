# Task: Haplotype-Aware Long-Read Error Correction Engine (Rust + PyTorch-CUDA)

## Objective

Upgrade the 3-stage long-read error-correction system in `/workspace` so that it accurately resolves haplotype- and paralog-specific sequences on noisy single-strand long reads while suppressing strand-biased pore errors, homopolymer deletion bias, structural alignment decoys, and chimeric overlaps.

Read the complete engineering specification, file schemas, edge-case rules, and Dual-Lock grading thresholds in `/workspace/CONTRACT.md` before making changes.

## Workspace Layout

- `/workspace/CONTRACT.md` — Authoritative I/O, coordinate, normalization, metric, and Dual-Lock threshold contract.
- `/workspace/engine/` — Pure-`std` Rust crate (`longread_ec`, builds offline via `cargo build --manifest-path /workspace/engine/Cargo.toml --release --offline` into `/workspace/engine/target/release/longread_ec`) implementing Stage 1 (`extract`) and Stage 3 (`consensus`).
- `/workspace/gpu_infer/infer.py` — PyTorch-CUDA Stage 2 inference engine (`cuda:0`) producing per-window base logits, informative-site probabilities, and read weights.
- `/workspace/run_pipeline.py` — End-to-end pipeline driver supporting single-dataset and `--batch-manifest` execution.
- `/workspace/smoke/` — Minimal public sanity test (`python3 /workspace/smoke/check_smoke.py`) checking build, GPU execution, and output schema only.

## Key Engineering Requirements

1. **Stage 1 Native Rust Engine (`/workspace/engine/`)**:
   - Fix extended CIGAR (`=`, `X`, `M`, `I`, `D`) and `cg:Z:` tag parsing across any optional PAF column.
   - Support asymmetric single-direction PAF records (handling target reads appearing in either PAF column 6 or column 1 with proper CIGAR inversion/reversal and first-wins pair deduplication).
   - Apply canonical indel left-alignment across repeats and homopolymers before window slicing so forward- and reverse-strand alignments align consistently.
   - Apply the `> 30 bp` structural indel filter strictly to **window-sliced** CIGAR operations, honor `--max-overlaps` (default `96`) without prematurely truncating minority haplotypes/paralogs, and accurately emit candidate supported positions into the pileup tensors.
   - Rebuild `/workspace/engine/target/release/longread_ec` in release mode offline.

2. **Stage 2 PyTorch-CUDA Inference (`/workspace/gpu_infer/infer.py`)**:
   - Execute deterministic GPU-accelerated inference on `--device cuda:0` within `<= 2.0 GiB` peak GPU VRAM and `<= 3.0 GiB` total RAM.
   - Jointly resolve multi-window haplotype/paralog structure (`K ∈ {1, 2, 3, 4}` including minority copies down to ~16%), handle chimeric query overlaps that switch haplotype mid-read, handle sparse-SNP interior windows and elevated target-read error at variant sites, and separate genuine haplotype/paralog variants (SNPs, short indels, homopolymer length variants) from strand-biased systematic errors even under coupled haplotype-strand skew.

3. **Stage 3 Native Rust Consensus & Read Splitting (`/workspace/engine/src/consensus.rs`)**:
   - Reconstruct high-accuracy haplotype-resolved corrected sequences across both supported and non-supported pileup columns without collapsing minority haplotypes or succumbing to strand-biased base or homopolymer deletion errors, while preserving exact coverage-dropout (`n_alns < 2`) fragment splitting and FASTA/TSV output schemas.

## Verification

Run the public sanity check first to confirm the build, GPU execution, and output schemas:
```bash
python3 /workspace/smoke/check_smoke.py
```
Note that `/workspace/smoke/` only verifies basic mechanics and schema compliance; hidden evaluation tests 10–18 adversarial genomic and sequencing regimes under the strict Dual-Lock thresholds and standalone Rust engine probes specified in `/workspace/CONTRACT.md`.
