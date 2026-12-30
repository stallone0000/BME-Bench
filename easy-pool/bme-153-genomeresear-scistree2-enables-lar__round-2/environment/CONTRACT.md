# Single-cell lineage reconstruction and serial plasma monitoring

## 1. Scope

The tumour reference is a rooted binary singlet lineage tree with one genotype column per droplet. The native search, read-count pipeline and serial monitor form one system. All programs run offline from `/workspace`. Only the supplied inputs and the current and past observations may inform outputs. Do not inspect evaluation code or processes, infer answers from filenames or identifiers, use precomputed case answers, or modify the evaluator. All three programs must exit successfully on valid inputs.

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
- `-v`: Verbose mode. For search modes print the following fields. The initial-tree mode has its own output below.
  - `Maximum log-likelihood: <float>` (see certificate tolerance below)
  - `Constructed single cell phylogeny: <newick>` (strictly binary rooted Newick string over exact cell names; trailing `;` optional on stdout)
  - And write imputed genotypes to `<input_prob_file>.genos.imp` with one line per site:
    `Site <1-based-site-index>\t<g_0> <g_1> ... <g_{n-1}>` (`g_c in {0, 1}`). A colon after the index and non-Site header lines are allowed. Site rows may appear in any order, exactly once each.
- `-r`: Rooted-SPR + ancestral SPR local search mode (also the default when neither `-n` nor `-q` is supplied).
- `-q`: NNI-only local search mode.
- `-n`: Neighbor-Joining initial tree only (printing `Initial tree from noisy genotypes: <newick>` in `-v` mode, with either the supplied names or 1-based indices).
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

Identifiers are nonempty Newick-safe alphanumeric or underscore strings. Site and cell order are arbitrary. A zero total means no information. The reference data include coalescent, outgroup, rare-subclone and highly unbalanced trees. Each proper internal clade carries at least one marker in the read-count cohorts. The direct probability matrices have no such guarantee.

For the single-cell observation model, given depth N and error e, alternate counts are binomial with probability e + (1−2e)q. Wild type has q=0. A heterozygote has q=0 or 1 with probability δ/2 each. Otherwise q is drawn from Beta(ρμ,ρ(1−μ)), with μ=0.5 or the skewed balance, approaching fixed μ at high concentration. Doublets start with the sum of the two binary genotypes as alternate copy count among four. Each chromosome drops independently with probability min(0.45,δ/2), conditional on at least one surviving. The surviving fraction sets the beta mean, with endpoints fixed. Error, amplification and dropout parameters in this stage are unknown.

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

## 5. Serial plasma assays

After each atlas is committed a separate process receives only that input, the unchanged atlas and successive assay messages.

```bash
python3 -u -m clt_infer.monitor --input <reads.npz> --atlas <output_dir>
```

Use UTF-8 JSON over standard input and output. Each input line is an object with field `op` and the fields below. For each message return a single JSON array followed by LF and flush it, at most 65,536 bytes including LF. Use stderr for diagnostics. Exit on EOF. The starter supplies the framing and loads the singlet submatrix. Every index below is a **zero-based original site row**, including in subset replies.

| op | Other fields | Required reply |
|---|---|---|
| `design` | `capacity` = 32, `error` and `depth` each of length m | Exactly 32 distinct integer indices in [0,m). One irreversible choice for the whole atlas. |
| `select` | `first` boolean, `count` = 8, real-valued `renewal`, `lag`, `purity`, `switch` | Exactly 8 distinct integer indices from the locked panel. |
| `update` | `alt` and `total` each of length 8 in the order just requested | One finite nonnegative weight per predicted singlet in original column order after removing declared doublets. The absolute error of the sum from 1 must be at most 1e-7. |

One design is followed by 96 independent series, 24 per regime. Each series has 12 consecutive select/update pairs. The first select has `first=true`, all others have `first=false`. The panel persists across series. Physical states, committed burden and probe stock reset at the start of each series. Each answer is final. Only requested observations from the current draw are released, after selection. The input and three atlas files must remain byte-identical.

### 5.1 Two lesions and two plasma fractions

This synthetic assay tracks an **index lesion** in the presence of another tumour source with different shedding kinetics. Both lesions use the same lineage tree. The target is the incoming lineage of the index lesion. Plasma measurements are dosage-normalized and independent of single-cell amplification skew.

Let G contain the true singlet columns of the true binary matrix. Let H contain the predicted singlet columns of the submitted matrix. At the start of a series, index burden x, residual index plasma z and background plasma u each equal the row means of G. Reported burden y starts at the row means of H. All these states have length m.

Each lesion has its own founder. On draw 1 the two founders are independent uniform draws from true singlets. On each subsequent draw the index founder is redrawn uniformly with probability `switch`, otherwise it persists. The background founder follows the same rule with probability 0.30 of redrawing. The processes are independent. Redraws may give the previous founder, and both lesions may share a founder. Let f[t] and h[t] be the respective columns of G. With r = `renewal`, l = `lag`, and p = `purity`, the current states are

```text
x[t] = (1-r) x[t-1] + r f[t]
z[t] = l z[t-1] + (1-l) x[t]
u[t] = 0.22 u[t-1] + 0.78 h[t]
```

The current r, l and p are independent uniform draws within the regime bounds, renewed each draw. Only the four parameters in `select` and the series boundary flag are observed alongside the requested count. The founders, switch events and state vectors remain hidden.

| Regime | p | l | r | switch |
|---|---|---|---|---|
| Dilution | 0.11–0.21 | 0.35–0.55 | 0.35–0.60 | 0.31 |
| Retention | 0.32–0.52 | 0.62–0.78 | 0.42–0.66 | 0.23 |
| Replacement | 0.18–0.32 | 0.33–0.52 | 0.50–0.70 | 0.51 |
| Slow turnover | 0.30–0.48 | 0.24–0.44 | 0.18–0.31 | 0.18 |

### 5.2 Assay allocation and reagent accounting

The **order** of the eight selected sites assigns them to two fractions of the same draw. Reply positions 0–3 sample a fraction with index share a = 0.56. Positions 4–7 have a = 0.24. The other lesion contributes the remaining share of the tumour DNA. Each site can occupy at most one slot per draw across both fractions.

Each panel site starts each series with **three single-use aliquots**, shared across fractions. Every request with positive stock consumes one aliquot immediately, even if the measurement fails. A depleted probe is a legal choice. It always gives `alt=total=0`, uses its slot and remains depleted. Unused aliquots expire at series end.

The error e and expected depth d for site s are fixed across both fractions and all series for an atlas. The design message supplies these independent site calibrations, uniform continuous in [0.0005, 0.011] and uniform integer in [2600, 8200] respectively. For a funded measurement D = total is Poisson(d), independently replaced by zero with probability 0.06. Conditional on the states and D, alt is binomial with D trials and probability

```text
e + (1-2e) p (a z[t,s] + (1-a) u[t,s]) / 2
```

Measurement noise is independent across draws, sites and fractions conditional on the states and calibration. Selection has no effect on the underlying trajectories. Future data, unselected measurements and failed counts cannot be requested later.

### 5.3 Committed estimates

For a submitted vector w of singlet weights, the evaluator commits the inferred index influx b and updates y on **all** sites, including unassayed sites. Every site uses the same weights. Later answers cannot revise these values.

```text
b[t] = H w[t]
y[t] = (1-r) y[t-1] + r b[t]
```

## 6. Gates and scoring

Reward is 1.0 only when every gate and every pooled and individual limit passes. Otherwise reward is 0.0. Limits are inclusive, using unrounded scores.

### 6.1 Mandatory gates

- Clean build via `make -C /workspace/src clean && make -C /workspace/src -j2`, executable native ELF at the stated path. Native tree search must influence atlas inference. During a live invocation check on a clean cohort at least one real HAPLOID call must have at least floor(0.5m) rows and floor(0.8n) columns. The live check uses a clean cohort with one thread and seed 7. The CLI must also succeed when native outputs are replaced by a valid reversed input-order caterpillar with matching likelihood and imputation. Its final set of proper clades must change under that substitution. A dummy invocation is invalid.
- The atlas must obey all schemas in §4, have at least two predicted singlets, and contain every predicted singlet exactly once in its binary tree. For each site, mutant singlets form exactly one node's descendant set or the empty set. Every declared doublet column equals the elementwise maximum of the two reported singlet columns. This union applies to the binary atlas. It does not convert doublets into separate lineages for the serial assay.
- For every direct search certificate the printed likelihood and the likelihood of the submitted imputation must each agree with §3.3 on the printed input probabilities within max(0.01, 1e-5 times the absolute exact tree likelihood). Imputation likelihood is the sum of log(p) over zero calls and log(1−p) over one calls. Each row's mutant set must be a clade or empty. Any maximizing clade is acceptable in a positive tie. Direct search runs include both headers, both thread counts, the flags in §3 and a 1-based warm start.
- At fixed seed with one thread, repeated atlas runs must agree on genotypes, proper clades and doublet IDs with unordered parent pairs. Direct one-thread runs must agree on proper clades and likelihood to absolute tolerance 1e-6. A repeated monitor session with the same atlas and observations must give byte-identical replies.
- Numerical stability includes an eight-cell, two-clade boundary check. A marker with 1200 reference and 1200 alternate reads in each of four cells and 2000 reference and 10 alternate in each remaining cell must be called in at least three of the balanced cells and none of the remaining cells. A completely uncovered site must be all zero. Pure reference or alternate counts up to 1500 also occur.
- The environment has two CPUs and 4096 MiB memory. Peak child RSS as measured by Linux RUSAGE_CHILDREN must be at most 3 GiB. Wall limits are 1500 s overall for verification, 320 s for the clean build, 240 s in aggregate for the ten direct benchmark calls, 90 s per such call, 30 s per native flag check, 60 s per native repeat, 45 s for the boundary CLI, 90 s per other atlas CLI (180 s if n ≥ 200), and 120 s per complete monitor session. The agent has 3600 s.

### 6.2 Atlas and native metrics

The suite covers 18 read-count cohorts up to 280 barcodes by 620 sites and ten direct probability matrices up to 400 cells by 820 sites. Direct benchmarks use `-v -r -u -T 2`. Atlas benchmarks use two threads and seed 7. The one-thread atlas repeat check uses seed 42. F1(A,B) = 2|A ∩ B|/(|A|+|B|), with F1=1 for two empty sets. Binary-array F1 uses sets of positive coordinates. Each loss below is computed within a cohort or matrix. Pooled values are unweighted arithmetic means over applicable cases.

- **Tree** is 1−F1 of the sets of proper clades, each with at least two leaves and fewer than all leaves of its own tree. Compare labels directly without projecting out mismatched calls.
- **Order** is 1−F1 of the sets of ordered pairs (i,j) whose mutant set at site j is nonempty and strictly contained in that at site i. Restrict both matrices to the true singlet columns.
- **Calls** is 1−F1 over the entire genotype matrix, plus the fraction of entries called mutant in wild-type-only artifact rows (zero when absent), plus the number of true singlets called doublets divided by the true singlet count.
- **Mixtures** is 1−F1 of the doublet ID sets plus 1−F1 of the two genotype matrices restricted to true doublet columns. Include only cohorts with true doublets.
- **Native tree** uses the tree loss above. **Advantage** is the returned tree's exact likelihood minus the generating tree's exact likelihood, divided by m. Both use §3.3 and the same clamped input.

| Axis | Measure | Pooled | Every applicable case |
|---|---|---:|---:|
| 1. Lineage | Tree | ≤ 0.172 | ≤ 0.405 |
| 2. Somatic reconstruction | Order | ≤ 0.048 | ≤ 0.127 |
| 2. Somatic reconstruction | Calls | ≤ 0.0217 | ≤ 0.053 |
| 3. Droplet mixtures | Mixtures | ≤ 0.0288 | ≤ 0.066 |
| 4. Native search | Native tree | ≤ 0.505 | ≤ 0.665 |
| 4. Native search | Advantage | ≥ 0.180 | ≥ 0.104 |

### 6.3 Serial metrics

Within each draw compute the mean over all m sites of (b−f)² for **influx** and (y−x)² for **burden**. The **late burden** measure uses the same burden errors from draws 9 through 12 inclusive, numbering the first draw 1. Use all 12 draws for the other two measures. For each measure, average the squared errors with equal weight for each included draw, series and atlas within each regime. Take the square root for regime RMSE. For pooled RMSE average the four regime mean squared errors before taking the square root. Each of the 15 limits applies separately.

| Scope | Axis 5. Influx RMSE ≤ | Axis 6. Burden RMSE ≤ | Axis 6. Late burden RMSE ≤ |
|---|---:|---:|---:|
| Pooled | 0.164 | 0.112 | 0.125 |
| Dilution | 0.172 | 0.117 | 0.130 |
| Retention | 0.158 | 0.120 | 0.132 |
| Replacement | 0.170 | 0.123 | 0.132 |
| Slow turnover | 0.154 | 0.086 | 0.102 |

## 7. Smoke check

`python3 /workspace/smoke/check_smoke.py` checks small native and atlas fixtures only. It does not measure accuracy, scaling or serial performance.
