# Haplotype-Aware Long-Read Error Correction — Engineering Contract

## 1. System Architecture & Mandatory Execution Path

The workspace implements a **3-stage hybrid Rust + PyTorch-CUDA** error-correction pipeline for single-strand long sequencing reads (Nanopore Simplex-like reads):

1. **Stage 1 — Native Rust Alignment & Pileup Feature Extractor** (`/workspace/engine/target/release/longread_ec extract`):
   - Compiled offline from the Rust crate in `/workspace/engine` (`cargo build --manifest-path /workspace/engine/Cargo.toml --release --offline`).
   - Parses raw FASTQ reads, all-vs-all PAF alignments with `cg:Z:` CIGAR strings, and an optional cluster role file (`0` = core read to correct, `1` = neighbor support read).
   - Normalizes overlap orientations and CIGAR operations, left-aligns indels within repeats/homopolymers, slices alignments into non-overlapping target windows, filters per-window structural indels, constructs per-window base/quality pileup tensors, and writes intermediate artifacts to `--out-dir`.
2. **Stage 2 — PyTorch-CUDA Multi-Site Phasing & Informative-Site Inference** (`/workspace/gpu_infer/infer.py`):
   - Reads Stage 1 feature tensors from `--feat-dir` and executes GPU-accelerated deterministic inference on `--device` (default `cuda:0`).
   - Writes per-window predicted target-haplotype base logits (`{wid}.base_logits.npy`), informative-site probabilities (`{wid}.info_probs.npy`), per-query-read haplotype weights (`{wid}.read_weights.npy`), and GPU telemetry (`gpu_stats.json`) to `--pred-dir`.
3. **Stage 3 — Native Rust Consensus & Read-Splitting Engine** (`/workspace/engine/target/release/longread_ec consensus`):
   - Combines Stage 1 pileup tensors and Stage 2 GPU predictions to reconstruct haplotype-resolved corrected read sequences (splitting reads across coverage-dropout windows) and emit informative-site annotations.

The top-level entry point `/workspace/run_pipeline.py` orchestrates Stages 1 -> 2 -> 3 in order and supports both single-dataset mode and warm multi-job batch mode (`--batch-manifest`).

### Mandatory Critical-Path Integrity Requirements
- `/workspace/engine/target/release/longread_ec` **MUST** remain a native compiled ELF executable built from `/workspace/engine` and **MUST** pass direct standalone invocation of both `extract` and `consensus` subcommands (bypassing `/workspace/engine` or replacing it with a script fails verification).
- Stage 2 **MUST** perform genuine PyTorch-CUDA tensor computation on the requested GPU device (`cuda:0`) and record accurate CUDA telemetry (`cuda_available: true`, `device_used: "cuda:0"`, `gpu_name`, `peak_vram_mb`) in `pred_dir/gpu_stats.json` and `work_dir/pipeline_stats.json`.
- End-to-end execution **MUST** be **100% deterministic**: two consecutive runs on identical inputs must produce identical FASTA sequences and identical informative-site classifications.

---

## 2. Command-Line Interfaces

### 2.1 Top-Level Pipeline (`/workspace/run_pipeline.py`)

**Single-dataset mode:**
```bash
python3 /workspace/run_pipeline.py \
  --reads <FASTQ> \
  --paf <PAF> \
  --out-fasta <FASTA> \
  --out-info <TSV> \
  [--cluster <TSV>] \
  [--window-size 4096] \
  [--max-overlaps 96] \
  [--work-dir <DIR>] \
  [--device cuda:0]
```

**Warm batch mode:**
```bash
python3 /workspace/run_pipeline.py \
  --batch-manifest <MANIFEST_TSV> \
  [--window-size 4096] \
  [--max-overlaps 96] \
  [--device cuda:0]
```
where `<MANIFEST_TSV>` is tab-separated with header:
```text
reads	paf	cluster	out_fasta	out_info	window_size	work_dir
```
A value of `-` or empty string in `cluster` or `work_dir` denotes `None`. When `work_dir` is provided, Stage 1 writes into `<work_dir>/features`, Stage 2 writes into `<work_dir>/preds`, and `run_pipeline.py` writes `<work_dir>/pipeline_stats.json`.

### 2.2 Compiled Rust Engine (`/workspace/engine/target/release/longread_ec`)

```bash
# Stage 1: feature extraction
/workspace/engine/target/release/longread_ec extract \
  --reads <FASTQ> \
  --paf <PAF> \
  --out-dir <FEAT_DIR> \
  [--cluster <TSV>] \
  [--window-size 4096] \
  [--max-overlaps 96]

# Stage 3: consensus reconstruction and splitting
/workspace/engine/target/release/longread_ec consensus \
  --reads <FASTQ> \
  --feat-dir <FEAT_DIR> \
  --pred-dir <PRED_DIR> \
  --out-fasta <FASTA> \
  --out-info <TSV> \
  [--window-size 4096]
```

### 2.3 GPU Inference Module (`/workspace/gpu_infer/infer.py`)
Must expose:
- Python callable `run_inference(feat_dir: Path, pred_dir: Path, device_str: str = "cuda:0") -> dict`
- CLI `python3 -m gpu_infer.infer --feat-dir <FEAT_DIR> --pred-dir <PRED_DIR> [--device cuda:0]`

---

## 3. Input Specifications & Alignment Normalization Rules

All genomic/read coordinates are **0-based, half-open** intervals `[start, end)`.

### 3.1 Input FASTQ (`--reads`)
- Standard 4-line FASTQ records (`@<read_id>[ <description>]`, uppercase/lowercase `ACGT` sequence, `+`, ASCII Phred+33 quality string of equal length).
- Reads strictly shorter than `window_size` (default `4096` bp) are skipped.

### 3.2 Optional Cluster Role TSV (`--cluster`)
- Tab-separated, headerless, two columns: `<role>\t<read_id>`.
- `role == 0`: **core read** (must be corrected and emitted in output FASTA and informative-site TSV).
- `role == 1`: **neighbor read** (used only as overlapping support for core reads; never emitted in output FASTA or informative-site TSV).
- If `--cluster` is omitted, all reads of length `>= window_size` act as both core and neighbor reads.

### 3.3 Input PAF (`--paf`)
Standard 12+ column tab-separated PAF:
`qname  qlen  qstart  qend  strand  tname  tlen  tstart  tend  nmatch  alnlen  mapq  [tags...]`

1. **CIGAR Tag Lookup**: Locate the `cg:Z:<CIGAR>` tag across **any** optional tag field (`index >= 12`), not solely the final column. Records without `cg:Z:` or self-alignments (`qname == tname`) are ignored.
2. **Extended CIGAR Support**: Must parse all standard and extended CIGAR operators `M`, `=`, `X`, `I`, `D`. Both `=` and `X` consume 1 target base and 1 query base (equivalent to `M` for coordinate advancement and pileup projection).
3. **Asymmetric Single-Direction PAF Support**: An all-vs-all aligner may emit only one orientation for a pair `(A, B)`. If a core read `T` appears in column 6 (`tname`, `is_target = true`), use the record directly. If a core read `T` appears in column 1 (`qname`, `is_target = false`), also ingest it for target `T` by swapping target/query roles (`T` span is `qstart..qend` of length `qlen`; query `Q` span is `tstart..tend` of length `tlen`) and transforming the CIGAR to `T`-as-target orientation:
   - Replace `I <-> D`.
   - If `strand == '-'`, reverse the sequence of CIGAR operations.
   - Merge adjacent identical operations after collapsing `=/X -> M`.
4. **Deduplication (First-Wins)**: After normalizing to `(target_id, query_id)`, if multiple PAF records exist for the same `(target_id, query_id)` pair, keep the **first** valid record encountered in file order and ignore subsequent duplicates.

Apply this rule separately for each core endpoint. The first record with both reads present, distinct IDs and a CIGAR reserves the pair before window filtering. A later duplicate cannot restore a window rejected for a structural indel. Column numbers in the PAF names above are one-based. Optional tags start at field 13 (index 12).

### 3.4 Canonical Indel Left-Alignment (`fix_cigar` Contract)
Aligners frequently right-align deletions/insertions on reverse-strand (`-`) alignments across homopolymers and tandem repeats while left-aligning them on forward-strand (`+`) alignments, splitting a single biological indel across opposite ends of a tract.

Before window slicing, for every normalized overlap `(target, query)` (with `query` already reverse-complemented when `strand == '-'`), every interior `I` or `D` operation bounded immediately on both sides by alignment match/mismatch blocks **MUST** be shifted left by the maximum offset `l <= prev_match_len` preserving base identity:
- For `Insertion(len)` at query offset `qpos`: shift left while `query[qpos - 1 - l] == query[qpos + len - 1 - l]`.
- For `Deletion(len)` at target offset `tpos`: shift left while `target[tpos - 1 - l] == target[tpos + len - 1 - l]`.
- Update preceding match block `-= l`, following match block `+= l`; drop zero-length blocks; if an indel reaches the very beginning of the CIGAR, remove it and record the corresponding coordinate advance `(tshift, qshift)`; merge adjacent identical operations.

Use forward target coordinates throughout. Reverse the quality string when reverse-complementing a query. Leading shifts advance the corresponding oriented cursor, leaving any uncovered target bases padded.

### 3.5 Non-Overlapping Windowing & Per-Window Structural Indel Filter
Let target read `T` have length `L >= W` (where `W = window_size`, default `4096`).
- Partition `T` into `N_w = ceil(L / W)` non-overlapping windows `w = 0, 1, ..., N_w - 1`.
- Window `w` spans target coordinates `[w * W, min((w + 1) * W, L))` with length `win_len = min((w + 1) * W, L) - w * W`.
- Edge threshold: `edge_thresh = floor(0.1 * W)` (`409` bp when `W = 4096`).
- An overlap with normalized target coordinates `[tstart, tend)` covers window `w` iff:
  - `(tend - tstart) >= W`, AND
  - Start coverage: `tstart < edge_thresh` when `w == 0`, else `tstart <= w * W`, AND
  - End coverage: `tend > L - edge_thresh` when `w == N_w - 1`, else `tend >= (w + 1) * W`.
- **Sliced `> 30 bp` Structural Indel Filter**: Slice the normalized CIGAR to the exact boundary offsets of window `w`. Discard the overlap from window `w` (and **only** window `w`) if any single clipped `I` or `D` operation within window `w` has length **strictly greater than `30` bp** (`clipped_len > 30`).
- **Overlap Retention**: Retain up to `--max-overlaps` (default `96`) valid overlaps per window without prematurely discarding minority haplotypes/paralogs (must honor `max_overlaps`, not truncate at 30). Rank by descending sliced identity (equal aligned base pairs divided by aligned pairs plus inserted and deleted bases), breaking ties by FASTQ input order.
- An insertion after the last base in a window belongs entirely to that window. Deletions crossing a boundary contribute only their intersecting length to each window. A missing base in a covered insertion slot is a strand-specific gap. Use `.` only outside coverage or for padding.

---

## 4. Intermediate Tensor & File Schemas

### 4.1 Stage 1 Outputs (`<feat_dir>`)
- `<feat_dir>/manifest.tsv` (tab-separated with header):
  ```text
  read_id	rid	read_len	n_windows	window_size
  ```
  One row per core read (filtered by `--cluster` if supplied, and `read_len >= window_size`).
- `<feat_dir>/reads/<read_id>/windows.tsv` (tab-separated with header):
  ```text
  wid	n_alns	win_len	pileup_len	n_supported
  ```
  One row per window `wid = 0 .. n_windows - 1`, where `n_alns` is the count of valid retained query overlaps in window `wid` (`0 <= n_alns <= max_overlaps`).
- For every **valid** window (`n_alns >= 2`), Stage 1 MUST write inside `<feat_dir>/reads/<read_id>/`:
  - `{wid}.bases.npy`: NumPy 2D array, dtype `uint8` (`|u1`), shape `[pileup_len, ncols]` where `ncols >= 1 + n_alns`.
    - Column `0` is the target read (`A, C, G, T` for target bases; `*` for insertion slots between target bases).
    - Columns `1 .. n_alns` are the retained overlapping query reads encoded in **strand-aware ASCII**:
      - Forward relative strand (`+`): `A, C, G, T` (base), `*` (deletion / no insertion).
      - Reverse relative strand (`-`): `a, c, g, t` (complemented base in target orientation), `#` (deletion / no insertion).
      - Uncovered edge or column padding: `.`.
    - Rows follow target-read order `(tpos, ins)` with `0 <= tpos < win_len`: `ins = 0` is the target base row (`col 0 != '*'`), followed by `ins = 1, 2, ...` for any insertion slots immediately following `tpos` (`col 0 == '*'`). All-gap insertion rows across retained non-`.` columns are dropped.
  - `{wid}.quals.npy`: NumPy 2D array, dtype `uint8` (`|u1`), same shape `[pileup_len, ncols]`, storing ASCII Phred+33 base qualities (`!` = 33 for gaps/padding).
  - `{wid}.supported.npy`: NumPy 2D array, dtype `uint16` (`<u2`), shape `[S, 2]`, listing `(tpos, ins)` pairs of candidate variable/supported pileup rows submitted to Stage 2.
  - `{wid}.qids.txt`: Plain-text file with `n_alns` lines listing the query `read_id` for columns `1 .. n_alns` in exact column order (enables multi-window linking of the same overlapping query read across windows of a target read).

### 4.2 Stage 2 Outputs (`<pred_dir>`)
- For every core read and every valid window (`n_alns >= 2`), Stage 2 writes inside `<pred_dir>/reads/<read_id>/`:
  - `{wid}.base_logits.npy`: NumPy 2D array, dtype `float32` (`<f4`), shape `[S, 5]`, ordered over `[A, C, G, T, *]` aligned 1-to-1 with `{wid}.supported.npy`. Argmax determines the predicted target-haplotype symbol at each supported row (ties broken deterministically by lowest class index `A < C < G < T < *`).
  - `{wid}.info_probs.npy`: NumPy 1D array, dtype `float32` (`<f4`), shape `[S]`, values in `[0.0, 1.0]`, aligned 1-to-1 with `{wid}.supported.npy`. Values `>= 0.5` classify the position as a true haplotype/paralog-informative variant site.
  - `{wid}.read_weights.npy`: NumPy 1D array, dtype `float32` (`<f4`), shape `[n_alns]`, non-negative per-query-read posterior weights aligned 1-to-1 with `{wid}.qids.txt` (columns `1 .. n_alns`).
- `<pred_dir>/gpu_stats.json` (and `<work_dir>/pipeline_stats.json` when `--work-dir` is given): JSON object containing at least:
  ```json
  {
    "device_used": "cuda:0",
    "cuda_available": true,
    "gpu_name": "...",
    "peak_vram_mb": 0.0,
    "n_reads": 0,
    "n_valid_windows": 0,
    "n_supported_total": 0
  }
  ```

---

## 5. Output Specifications & Read-Splitting Rules

### 5.1 Corrected Reads FASTA (`--out-fasta`)
- Contains corrected sequences **only** for core reads (`role == 0`, or all reads `>= window_size` when `--cluster` is omitted) that have at least one valid window (`n_alns >= 2`).
- **Valid-Window Contiguous Splitting**:
  - Trim leading and trailing invalid windows (`n_alns < 2`).
  - Partition the remaining windows into maximal contiguous runs of valid windows (`n_alns >= 2`); every interior invalid window (`n_alns < 2`) breaks the read into separate output fragments.
  - If a core read yields `1` fragment, write header `><read_id>` (followed by ` <description>` if the input FASTQ header had one).
  - If a core read yields `M >= 2` fragments, write headers `><read_id>:0`, `><read_id>:1`, ..., `><read_id>:(M-1)` in ascending target-window order.
  - Emit uppercase `A, C, G, T` bases only (omit deletions `*`) in the original target read's strand orientation.

### 5.2 Informative-Site Predictions TSV (`--out-info`)
Tab-separated file with exact header:
```text
read_id	window_id	tpos	ins	info_prob	pred_base
```
- Emits one row per `(tpos, ins)` entry evaluated across valid windows of core reads (`window_id` is 0-based `wid`; `0 <= tpos < win_len`; `ins == 0` for target base positions and `ins >= 1` for insertion slots immediately after `tpos`).
- `info_prob` is a float in `[0.0, 1.0]`; sites with `info_prob >= 0.5` are evaluated as predicted true haplotype/paralog-informative variant sites.
- `pred_base` is one of `A`, `C`, `G`, `T`, `*`.

---

## 6. Biomedical Regime Space & Hidden Stress Characteristics

The hidden evaluation suite tests generalization across **10–18 distinct non-stationary genomic and nanopore sequencing regimes** (each with 16–18 core reads and 38–76 overlapping pool reads spanning ~25–30 kbp loci, `W = 4096`):

1. **Multi-Ploidy & Paralogous Segmental Duplications (`K ∈ {1, 2, 3, 4}`)**:
   - Diploid loci (`K = 2`) with both balanced (`50:50`) and severe coverage skew (minority haplotype down to `~18–20%`).
   - 3-copy and 4-copy paralogous segmental duplication loci (`K = 3, 4`) with balanced and severely skewed copy abundances (minority paralog down to `~16–18%`), including paralogous sequence variants (PSVs) shared by subsets of copies (e.g., 1-vs-2, 1-vs-3, 2-vs-2, and multi-allelic sites).
2. **Strand-Biased Systematic Pore Errors & Coupled Haplotype-Strand Skew**:
   - Motif-specific systematic sequencing errors (substitutions and deletions) concentrated heavily on a single genomic strand (up to `~70–85%` error rate on the biased strand vs low error on the opposite strand).
   - Both globally strand-skewed loci (up to `~75%` reads on the biased strand) and **coupled haplotype-strand skew** (e.g., haplotype 0 is `~80%` forward-strand while haplotype 1 is `~80%` reverse-strand), where naive strand-independence tests falsely reject true variants and naive majority consensus calls systematic strand errors.
3. **Homopolymer Indel Bias, Overlapping Quality Distributions & Reverse-Strand Indel Shift**:
   - Homopolymer tracts (6–9 bp) exhibiting strong strand-asymmetric deletion bias (up to `~70–82%` deletion rate on the biased strand vs `~14–22%` on the clean strand) with realistic overlapping Phred base-quality distributions across strands.
   - Reverse-strand alignments carrying right-aligned indels across homopolymers, plus genuine heterozygous/paralogous homopolymer length variants (`±2–3 bp`) and short non-homopolymer indel variants (`2–6 bp`).
4. **Cross-Window Haplotype Sparsity & Target-Read Variant Errors**:
   - Interior windows containing as few as a single polymorphic site (or zero SNPs in adjacent tracts) combined with elevated target-read basecalling error at variant sites (up to `~42%` target allele error at SNPs), preventing purely single-window or naive target-matching schemes from identifying the target read's true haplotype.
5. **Chimeric Query Overlaps**:
   - Up to `~50%` of overlapping pool reads switching haplotype identity mid-read (including late breakpoints after 60–75% of the read length), which corrupt global read-level clustering if a single static haplotype assignment is assumed across all windows of a read.
6. **Extended CIGAR, Asymmetric PAF, Structural Indel Decoys & Dropout Splits**:
   - Extended `=/X` CIGAR strings, asymmetric single-direction PAF pairs (`tname`/`qname` swapped), balanced `35–45 bp` structural-variant indel decoys injected into overlapping reads, and low-coverage/structural-decoy interior dropout windows (`n_alns < 2`) requiring exact fragment splitting.
7. **Combined Full-Stress High-Complexity Loci**:
   - Simultaneous interaction of 3-copy minority paralogs, coupled haplotype-strand skew, strand-biased hotspots, chimeric overlaps, sparse interior windows, elevated target SNP errors, homopolymer indel shifts, extended CIGAR, asymmetric PAF, structural decoys, and coverage dropouts.

---

## 7. Quantitative Evaluation Metrics & Dual-Lock Acceptance Criteria

### 7.1 Metric Definitions
For each regime, every core read `r` of true haplotype `h` has ground-truth valid window runs (`n_alns >= 2` after exact Section 3 rules), mapping to ground-truth haplotype reference fragments `[rs_k, re_k)` on haplotype `h`. Emitted fragments for `r` are paired in order with expected fragments (and reverse-complemented when `r` originates from the `-` genomic strand) and globally aligned to `hap[h][rs_k:re_k]` via banded Levenshtein alignment. A mismatch, inserted base or deleted base costs one. Matches cost zero. The half-bandwidth is the absolute length difference plus 180. Traceback prefers diagonal, then deletion from the reference, then insertion into the query. Include only insertions strictly inside the two flanking endpoints of a scored interval. Switch pairs never cross fragment boundaries.

1. **Total Base Error Rate (`err_per_10kbp`, lower is better)**:
   $$\text{err\_per\_10kbp} = 10000 \times \frac{\text{mismatches} + \text{insertions} + \text{deletions}}{\text{aligned\_ref\_bp}}$$
2. **Indel Error Rate (`indel_per_10kbp`, lower is better)**:
   $$\text{indel\_per\_10kbp} = 10000 \times \frac{\text{insertions} + \text{deletions}}{\text{aligned\_ref\_bp}}$$
3. **Haplotype Variant-Site Error (`hap_site_err`, lower is better)**:
   Across all ground-truth variant sites (SNPs, short indels, homopolymer length variants) strictly interior to each aligned fragment (`>= 20 bp` from fragment ends), compare the 2-bp-flanked called sequence `flank_L + obs + flank_R` against `flank_L + allele[h_true] + flank_R`:
   $$\text{hap\_site\_err} = \frac{\text{mismatched\_variant\_sites}}{\text{checked\_variant\_sites}}$$
4. **Intra-Read Haplotype Switch Error (`switch_err`, lower is better)**:
   Restricting to interior variant sites whose 2-bp-flanked call uniquely matches one of the `K` true haplotype alleles, let `h_1, h_2, ..., h_m` be the sequence of matched haplotype indices along a fragment:
   $$\text{switch\_err} = \frac{\sum_{j=1}^{m-1} \mathbb{I}[h_j \neq h_{j+1}]}{\sum_{\text{fragments}} \max(0, m - 1)}$$
5. **Informative-Site F1 (`info_f1`, higher is better)**:
   Let `E` be the set of `(read_id, wid, vid)` for all ground-truth variants strictly interior (`>= 12 bp` from window boundaries) to valid windows of core reads. Each predicted TSV row with `info_prob >= 0.5` maps `gpos = wid * W + tpos` to locus column `c`:
   - For `ins == 0`: matches variant `vid` if `c` falls in `[locus_start, locus_end)` for SNPs, or `[locus_start - 1, locus_end]` for indels / homopolymer length variants.
   - For `ins > 0`: matches variant `vid` if `c`, `c + 1`, or `c - 1` falls in the variant span above.
   The window interior is the inclusive range of locus columns mapped from target positions after removing 12 bases at each end. The whole variant span must fit. A call matching a variant wholly within the window but outside that interior is ignored for F1. Windows of length at most 24 supply no expected variants.
   Matched `(read_id, wid, vid)` tuples in `E` form deduplicated true positives `TP`; unmatched predictions deduplicated by `(read_id, wid, floor(c / 2))` form false positives `FP`; missed tuples in `E` form false negatives `FN`:
   $$\text{info\_f1} = \frac{2 \cdot \text{TP}}{2 \cdot \text{TP} + \text{FP} + \text{FN}}$$
6. **Structural Integrity Invariants**:
   - **Base Recall (`base_recall`)**: `aligned_ref_bp / expected_valid_ref_bp`.
   - **Exact Read-Splitting Accuracy (`split_exact`)**: fraction of core reads with at least one valid run whose fragment headers follow §5.1, whose emitted fragment count equals the expected valid-run count AND each fragment length differs from its expected length by at most `max(120, floor(0.05 * expected_len))` bp.

Micro-averages use summed counts before division. A zero denominator for a haplotype or switch error gives zero. A regime with no expected variants has no individual F1 score. In a monomorphic regime require `10000 × FP / expected_valid_ref_bp <= 2.0`. Its false positives still enter pooled F1. Compare per-10-kbp metrics rounded to four decimals and fractions rounded to six decimals using nearest-even rounding.

### 7.2 Dual-Lock Passing Thresholds
A submission **PASSES** if and only if **ALL** of the following hold simultaneously:

1. **System Integrity & Resource Locks**:
   - Native ELF binary `/workspace/engine/target/release/longread_ec` passes standalone `extract` and `consensus` verification probes (extended `=/X` CIGAR, asymmetric PAF, per-window sliced `> 30 bp` indel filter, homopolymer left-alignment).
   - Zero crashed regimes; genuine CUDA GPU execution (`cuda_available == true`, `device_used == "cuda:0"`).
   - Peak GPU VRAM `<= 2.0 GiB`; peak process RAM `<= 3.0 GiB`; deterministic output across consecutive runs.

2. **Lock 1 — Pooled Quantitative Thresholds** (micro-averaged counts across all hidden regimes):

| Metric | Direction | Required Threshold |
| --- | --- | --- |
| `err_per_10kbp` | lower is better | `<= 5.40` |
| `indel_per_10kbp` | lower is better | `<= 5.25` |
| `hap_site_err` | lower is better | `<= 0.0036` (`0.36%`) |
| `switch_err` | lower is better | `<= 0.0019` (`0.19%`) |
| `info_f1` | higher is better | `>= 0.9770` |
| `base_recall` | higher is better | `>= 0.9900` |
| `split_exact` | higher is better | `>= 0.9800` |

3. **Lock 2 — Per-Regime Worst-Case Ceilings** (must hold on **every individual regime**):

| Metric | Direction | Required Ceiling / Floor |
| --- | --- | --- |
| `max_err_per_10kbp` | lower is better | `<= 20.50` |
| `max_indel_per_10kbp` | lower is better | `<= 20.30` |
| `max_hap_site_err` | lower is better | `<= 0.0230` (`2.3%`) |
| `max_switch_err` | lower is better | `<= 0.0080` (`0.8%`) |
| `min_info_f1` | higher is better | `>= 0.9550` |
| `min_base_recall` | higher is better | `>= 0.9800` |
| `min_split_exact` | higher is better | `>= 0.9000` |
