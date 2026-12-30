# Single-Cell Lineage Tree & Somatic Genotype Inference Contract

## 1. Overview

This workspace provides a C++11 infinite-sites phylogenetic search codebase (`/workspace/src/`) and a Python single-cell genomics inference package (`/workspace/clt_infer/`). You must engineer both subsystems so that:

1. **Native C++ Infinite-Sites Local Search Engine (`/workspace/src/clt_engine`)** scales to large single-cell cohorts (up to `n = 400+` cells and `m = 850+` variant sites) and escapes local optima via fast rooted subtree-prune-and-regraft (rSPR), ancestral regrafting, subtree re-rooting, and missing-data-aware initialization under the exact infinite-sites maximum likelihood objective.
2. **End-to-End Single-Cell DNA-seq Inference Pipeline (`python3 -m clt_infer.cli`)** reconstructs the rooted binary singlet cell lineage tree, calls exact tree-consistent somatic genotypes, and detects & decomposes droplet doublets directly from noisy raw allelic read counts `(ref_counts, alt_counts)` — invoking `/workspace/src/clt_engine` as its phylogenetic search backend.

---

## 2. Single-Cell DNA-seq Domain & Data Characteristics

Raw single-cell DNA sequencing (scDNA-seq) count matrices `(ref_counts, alt_counts)` of shape `(m, n)` (where `m` is the number of candidate SNV sites and `n` is the total number of sequenced cell barcodes) arise from a rooted binary somatic cell lineage tree $T^*$ over $n_{\text{sing}}$ true singlet cells plus $n_{\text{dbl}} \ge 0$ doublet barcodes ($n = n_{\text{sing}} + n_{\text{dbl}}$, column order arbitrarily permuted):

- **Infinite-Sites Somatic Evolution**: Each true somatic mutation arises once on a non-root branch of $T^*$, conferring heterozygous mutant state `G = 1` (`0/1`) to all singlet descendants in that clade and wild-type state `G = 0` (`0/0`) to all other singlets.
- **Heterogeneous Per-Cell Allelic Dropout (ADO)**: Dropout rates $\delta_c \in [0.03, 0.85]$ vary substantially across cells (including cohorts mixing high-quality nuclei with degraded/FFPE nuclei, or clade-correlated dropout/depth asymmetry). Under ADO at a heterozygous site, either the mutant allele drops out (yielding wild-type-like reads) or the reference allele drops out (yielding homozygous-alt-like reads).
- **Whole-Genome Amplification (WGA) Overdispersion**: Non-dropout heterozygous read counts exhibit cell-dependent allelic amplification skew (Beta-Binomial overdispersion ranging from near-Binomial to severe MDA skew with concentration $\rho_c \approx 0.8$–$5.0$ at deep coverage).
- **Site-Specific Error Hotspots & Artifact Sites**: Per-site sequencing/PCR/mapping error rates $\epsilon_s$ vary across sites. Some cohorts contain false-positive hotspot SNVs ($\epsilon_s \approx 0.08$–$0.16$) and pure wild-type mapping/paralog artifact sites (`G = 0` in every cell, uniform background alt fraction $\epsilon_s \approx 0.16$–$0.26$).
- **Subclonal Copy-Number Allelic Skew**: A tumor subclone may exhibit chromosomal copy-number imbalance shifting its heterozygous mutant allele balance away from `0.5` (e.g., to `~0.20–0.30`).
- **Missing Coverage & Low Depth**: Zero-read entries (`ref = 0, alt = 0`) are uninformative missing observations and may exceed `35%–45%` of entries in sparse/low-coverage regimes.
- **Droplet Doublets**: Up to `~15%` of barcodes may represent doublets combining two distinct singlets $(a, b)$ from diverged clades, with true union genotype $G_{s,d} = \max(G_{s,a}, G_{s,b})$ and diploid 4-chromosome allele dosage (`0/4` when both wild-type, `1/4` when heterozygous in one parent, `2/4` when heterozygous in both parents, subject to chromosome-level dropout and amplification dispersion). Doublets share the **same total read-depth distribution** as singlets (library normalization); depth alone does not separate doublets from singlets. Cohorts may also contain `0%` doublets or small rare subclones (`~5–6` cells) that must not be falsely discarded as doublets.

---

## 3. Deliverable 1: Native C++ Engine (`/workspace/src/clt_engine`)

### 3.1 Build & CLI Contract
`/workspace/src/Makefile` must build `/workspace/src/clt_engine` cleanly via:
```bash
make -C /workspace/src clean && make -C /workspace/src
```

Command-line invocation:
```bash
/workspace/src/clt_engine [options] <input_prob_file>
```
Required options:
- `-v`: Verbose mode. Must print:
  - `Maximum log-likelihood: <float>` (accurate to at least `1e-2` of exact evaluation)
  - `Constructed single cell phylogeny: <newick>` (strictly binary rooted Newick string over exact cell names; trailing `;` optional on stdout)
  - And write imputed genotypes to `<input_prob_file>.genos.imp` with one line per site:
    `Site <1-based-site-index>\t<g_0> <g_1> ... <g_{n-1}>` (`g_c in {0, 1}`).
- `-r`: Rooted-SPR + ancestral SPR local search mode (also the default when neither `-n` nor `-q` is supplied).
- `-q`: NNI-only local search mode.
- `-n`: Neighbor-Joining initial tree only (printing `Initial tree from noisy genotypes: <newick>` in `-v` mode).
- `-u`: Enable subtree re-rooting refinement.
- `-s <max_iters>`: Maximum local search iterations (positive integer; default `1000`).
- `-i <init_tree_file>`: Optional Newick initial tree file (1-based cell indices `1..n`) to warm-start local search.
- `-T <nthreads>`: Number of worker threads (positive integer; default `1`, must support `-T 1` and `-T 2`).

### 3.2 Input Probability File Format
`HAPLOID` text format:
- Line 1: `HAPLOID` (with implicit cell names `1 .. n`), OR `HAPLOID <num_sites> <num_cells> <cell_name_1> ... <cell_name_n>`.
- Next `m` lines: `n` whitespace-separated floating-point probabilities $p_{s,c} = P(G_{s,c} = 0)$ for site $s \in \{0, \dots, m-1\}$ and cell $c \in \{0, \dots, n-1\}$.
- Clamping convention: all probabilities are clamped to $[10^{-5},\ 1 - 10^{-5}]$. Entries equal to `0.5` represent uninformative / missing observations.

### 3.3 Exact Infinite-Sites Log-Likelihood Objective
Given clamped probabilities $p_{s,c} \in [10^{-5}, 1 - 10^{-5}]$ and a rooted strictly binary tree $T$ with leaf set $L(T) = \{0, \dots, n-1\}$ and node set $V(T)$ (all leaves and internal nodes, including the root):
$$Q_T(s, v) = \sum_{c \in L_T(v)} \log\frac{1 - p_{s,c}}{p_{s,c}}, \qquad v \in V(T)$$
$$\ell(T) = \sum_{s=0}^{m-1} \left( \sum_{c=0}^{n-1} \log p_{s,c} + \max\Big(0,\ \max_{v \in V(T)} Q_T(s, v)\Big) \right)$$
For each site $s$, if $\max_{v \in V(T)} Q_T(s, v) > 0$, the optimal imputed genotype sets $\hat{G}_{s,c} = 1$ for $c \in L_T(v^*_s)$ and $0$ otherwise; if $\max_{v \in V(T)} Q_T(s, v) \le 0$, then $\hat{G}_{s,c} = 0$ for all $c$.

---

## 4. Deliverable 2: End-to-End scDNA-seq Pipeline (`python3 -m clt_infer.cli`)

### 4.1 CLI Contract
```bash
python3 -m clt_infer.cli --input <reads.npz> --output <output_dir> [--threads <k>] [--seed <seed>]
```
The pipeline MUST invoke the compiled native C++ binary `/workspace/src/clt_engine` on its critical phylogenetic search path.

### 4.2 Input Archive Schema (`<reads.npz>`)
NumPy `.npz` archive (`allow_pickle=False`) containing:
- `ref_counts`: integer array of shape `(m, n)`, non-negative reference allele read counts.
- `alt_counts`: integer array of shape `(m, n)`, non-negative alternate allele read counts.
- `cell_names`: 1D string array of length `n` (unique cell identifiers, e.g., `c1, ..., cn`).
- `site_names`: 1D string array of length `m` (unique site identifiers, e.g., `s1, ..., sm`).

### 4.3 Output Artifacts in `<output_dir>`
1. `tree.nwk`: Single-line rooted strictly binary Newick string ending with `;` whose leaf labels are **exact** strings matching the predicted singlet set $\hat{S} = \text{cell\_names} \setminus \hat{D}$ (no duplicate leaves, every internal node has exactly 2 children).
2. `genotypes.npy`: Binary integer array (`0` or `1`, `int8`/`int32`) of shape `(m, n)` aligned to `(site_names, cell_names)`.
3. `doublets.json`: UTF-8 JSON object containing at minimum:
   ```json
   {
     "doublets": [
       {"cell": "<doublet_cell_name>", "parent1": "<singlet_1>", "parent2": "<singlet_2>"}
     ]
   }
   ```
   - Every `"cell"` entry must be unique and belong to `cell_names`.
   - Every `"parent1"` and `"parent2"` must be distinct (`parent1 != parent2`) and belong to the predicted singlet set $\hat{S}$ (leaves of `tree.nwk`).

---

## 5. Hard Invariants (Mandatory Pass on Every Test Case)

Any violation of any hard invariant results in score `0.0`:
- **I1 (C++ Engine Build & Hot-Path Execution)**: `/workspace/src/clt_engine` compiles cleanly via `make -C /workspace/src` and executes on the critical path of both the direct engine suite and `clt_infer.cli`.
- **I2 (Rooted Infinite-Sites Singlet Consistency)**: On every regime, for every site $s \in \{0, \dots, m-1\}$, the set of predicted singlets with `genotypes[s, c] == 1` MUST be either the empty set $\emptyset$ OR the exact leaf set $L_{\hat{T}}(v)$ of a node $v$ in `tree.nwk`.
- **I3 (Doublet Parental Union Consistency)**: For every declared doublet `(d, p1, p2)` in `doublets.json`, `genotypes[:, d]` MUST equal `np.maximum(genotypes[:, p1], genotypes[:, p2])` elementwise across all $m$ sites.
- **I4 (Exact C++ Engine Objective Certificate)**: On every direct C++ engine test matrix, the printed `Maximum log-likelihood`, `Constructed single cell phylogeny`, and `.genos.imp` genotype calls MUST agree with independent evaluation of Section 3.3 (on the exact probabilities written in the input file) within `max(1e-2, 1e-5 * |ll|)` tolerance, with zero infinite-sites conflicts.
- **I5 (Determinism)**: Running with fixed `--seed` and `--threads 1` produces deterministic results.

---

## 6. Evaluation Metrics & Dual-Lock Passing Thresholds

Evaluation runs offline inside the container across:
- **14 hidden single-cell DNA-seq regimes** (`R01..R14`, spanning clean baselines, extreme bimodal/heterogeneous per-cell ADO, MDA Beta-Binomial overdispersion, FP hotspots & paralog artifact sites, heavy doublet contamination, deep unbalanced caterpillar trees, sparse low-coverage missingness, rare subclones, subclonal CNV allelic skew, misleading root-outgroup ADO asymmetry, and large-scale cohorts up to `n ~ 280, m ~ 620`), and
- **6 hidden direct C++ engine benchmark matrices** (`E01..E06`, up to `n = 400, m = 820`).

### Metric Definitions
1. **Rooted Lineage Tree Error (`tree_err`)**: Let $\mathcal{C}(T)$ be the set of all non-trivial proper clades ($2 \le |C| \le |L(T)| - 1$) of rooted binary tree $T$.
   $$\text{TreeF1}(T^*, \hat{T}) = \frac{2 \, |\mathcal{C}(T^*) \cap \mathcal{C}(\hat{T})|}{|\mathcal{C}(T^*)| + |\mathcal{C}(\hat{T})|}, \qquad \text{tree\_err} = 1 - \text{TreeF1}$$
   Note that clades are compared directly without projecting out unremoved doublets or dropped singlets.
2. **Mutation Ancestor-Descendant Ordering Error (`mut_err`)**: On the true singlet columns across all $m$ sites, let $E_{\text{AD}}(G) = \{(i, j) : i \ne j,\ G_j \ne 0,\ G_i \ge G_j,\ G_i \ne G_j\}$ be the set of strict ancestor-descendant ordered site pairs. Let $\text{MutAD\_F1}$ be the F1 score between $E_{\text{AD}}(G^*)$ and $E_{\text{AD}}(\hat{G})$, and $\text{mut\_err} = 1 - \text{MutAD\_F1}$.
3. **Somatic Genotype Calling Error (`geno_err`) & Artifact FP Rate (`art_fp`)**: Let $\text{GenoF1}$ be the mutant-state (`1`) F1 score across all $m \times n$ entries of $G^*$ vs $\hat{G}$; $\text{geno\_err} = 1 - \text{GenoF1}$. On regimes with wild-type-only artifact sites, $\text{art\_fp}$ is the mean fraction of artifact site entries predicted as `1`.
4. **Doublet Detection & Decomposition (`dbl_err`, `dbl_geno_err`, `false_dbl_rate`)**:
   - On regimes with $n_{\text{dbl}} > 0$: $\text{dbl\_err} = 1 - \text{DoubletF1}$ (set F1 of predicted vs true doublet cell IDs), and $\text{dbl\_geno\_err} = 1 - \text{DoubletGenoF1}$ (mutant-state F1 of $\hat{G}$ vs $G^*$ restricted to true doublet columns).
   - On all 14 regimes: $\text{false\_dbl\_rate} = |\hat{D} \setminus D^*| / |S^*|$.
5. **Direct C++ Engine Optimality & Scalability (`E01..E06`)**:
   - Per-site log-likelihood advantage relative to ground-truth tree $T^*_e$: $\Delta\ell_e = (\ell(\hat{T}_e) - \ell(T^*_e)) / m_e$.
   - Engine rooted clade error: $\text{engine\_tree\_err}_e = 1 - \text{TreeF1}(T^*_e, \hat{T}_e)$.
   - Total C++ engine wall-clock runtime across `E01..E06` with `-T 2`.

### Passing Criteria (ALL Required Simultaneously)

| Axis | Pooled Metric Requirement | Per-Regime / Safety Ceiling |
|---|---|---|
| **Hard Invariants** | I1, I2, I3, I4, I5 = 100% pass | Zero violations on any regime or engine matrix |
| **Axis 1: Lineage Tree Topology** | `mean(tree_err) <= 0.200` | `max(tree_err) <= 0.390` across all 14 regimes |
| **Axis 2: Mutation Ordering** | `mean(mut_err) <= 0.068` | `max(mut_err) <= 0.140` across all 14 regimes |
| **Axis 3: Genotype & Artifact Control** | `mean(geno_err) <= 0.035` | `max(geno_err) <= 0.066` AND `max(art_fp) <= 0.020` |
| **Axis 4: Doublet Detection & Decomposition** | `mean(dbl_err) <= 0.035` AND `mean(dbl_geno_err) <= 0.048` | `max(dbl_err) <= 0.080` AND `max(false_dbl_rate) <= 0.020` across all 14 regimes |
| **Axis 5: Direct C++ Engine (`E01..E06`)** | `mean(Delta_ll) >= +0.078` AND `mean(engine_tree_err) <= 0.425` | `min(Delta_ll) >= +0.000` AND total runtime `<= 60.0s` (with `-T 2`) |

---

## 7. Public Smoke Verification

Run the minimal format & invariant sanity check (which only validates interfaces and hard invariants on tiny smoke fixtures, not hidden stress regimes):
```bash
python3 /workspace/smoke/check_smoke.py
```
