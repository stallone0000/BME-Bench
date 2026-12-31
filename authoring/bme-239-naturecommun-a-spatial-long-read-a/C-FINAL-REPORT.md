# Role C Final Gate Adjudication Report — `bme-239-naturecommun-a-spatial-long-read-a`

- **Task ID**: `bme-239-naturecommun-a-spatial-long-read-a`
- **Subdomain / Stack**: `T05_CSB` / `compbio-gpu` (`gpu_required: false`, offline 2-CPU ARM64 execution)
- **Round / Gate Mode**: Round 2 / `sol62_medium_x1` (`openai/gpt-6.2-sol`, effort `medium`)
- **Final Verdict**: **`finalized`** (`sol62-medium-unsolved-0of1`, score **98 / 100**)
- **Verified UTC**: `2026-12-31T08:07:30Z`

---

## 1. Native Harbor 0.28.0 Difficulty Gate Audit (`gpt-6.2-sol medium`)

- **Trial Directory**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-239-naturecommun-a-s-r2-a1-1798703034/bme-239-naturecommun-a-spatial-l__WcCAm9s`
- **Execution Validity**: **VALID (Zero Infra/Proxy/Docker Errors)**
  - `result.json`: `exception_info: null`, `reward_valid: true`, `verifier_result: {"rewards": {"reward": 0.0}}`, task checksum `406b682916ff55befee5441e5b2973f98cab3154d3f5cabac49b639c0a6967a6`.
  - Exact checksum parity confirmed against Round 2 native Harbor baselines on the same commit:
    - `ora-r2` (`bme-pf-bme-239-naturecommun-a-spatial-ora-r2`): `reward = 1.0`, `exception_info = null`.
    - `nop-r2` (`bme-pf-bme-239-naturecommun-a-spatial-nop-r2`): `reward = 0.0`, `exception_info = null`.
  - `trial.log` & `agent/trajectory.json`: Clean container startup and Codex 0.179.0 execution (`85` turns / `83` trajectory steps, `68` command executions, `24,405` reasoning output tokens / `49,198` total output tokens, `1,111s` agent runtime under the `3,600s` budget, `70.654s` verifier runtime under the `600s` budget, `fatal_error: null`).
- **Root Cause of Failure (Genuine Modeling Error, Zero Task/Grader Unfairness)**:
  - The solver read `CONTRACT.md` and starter files, built and compiled an ARM64 C shared library (`splice_decode.c` → `splice_decode.so`) performing quality-aware cassette DP alignment, iterated across 12 revisions of `umi_filtering.py` using its own synthetic harness (`/tmp/splice_probe.py`), and passed `smoke.py` as well as **8/8 `structural_invariants`** on the hidden verifier (`51/118` passed, `67/118` failed).
  - Across all four regimes, it passed `escape` (`combined_pooled = 0.1053 <= 0.1906`) and most `phantom` checks (failing `combined_burst_phantom`: `0.0624 > 0.0535`), but severely failed `spatial` (`0.4746` vs `0.0253`), `family` (`0.6868` vs `0.0651`), and `lost_rep` (`0.4587` vs `0.0893`).
  - Trajectory inspection (`_Shape.insert_shift` / `_Shape.relation` in `umi_filtering.py` and `/tmp/splice_probe.py`) pinpoints the exact cause: `CONTRACT.md` explicitly specifies that *"Blocks describe the observed insert in increasing gene-local reference coordinates... the insert in tag-first order is the reverse complement of the spliced reference sequence. The first and last outer coordinates can jitter independently by up to four bases from the latent ends."* Both the original Role A simulator and Role B's independent `tests/generator.py` implement this literally (applying outer ±4 bp jitter to the observed exon blocks before slicing the reference). In contrast, the solver assumed copies of the same molecule must share identical insert-start prefixes (or differ only by `1–2` leading `'T'` bases from the poly-T tail) and returned `relation = 0.0` (conflicting insert) whenever 3' outer jitter shifted the insert start, shattering authentic multi-copy families into competing modes and over-abstaining on ~47% of authentic reads.
  - No task defect, ambiguity, or grader trap exists; the failure is 100% genuine biomedical/algorithmic modeling failure on a fair, verified contract (`oracle` passes `118/118` with `16.11%–23.43%` binding headroom).

---

## 2. Absolute Final Gate — Paper, Official Repo & Day-1 Anonymity

- **2025 Full-Text Paper**:
  - `authoring/bme-239-naturecommun-a-spatial-long-read-a/paper.txt`: **153,156 bytes** (`>= 14,000` chars).
  - `authoring/bme-239-naturecommun-a-spatial-long-read-a/paper.pdf`: Valid PDF 1.7, **85 pages**, **3,718,177 bytes** (*Nature Communications* 2025, DOI `10.1038/s41467-025-63301-9`; supplied 10 June 2025 bioRxiv full text, DOI `10.1101/2025.06.10.658877`).
- **Official Upstream Repository**:
  - `authoring/bme-239-naturecommun-a-spatial-long-read-a/upstream-repo/`: Verified `https://github.com/algbio/spl-isoquant` at `HEAD 4fcbd0dff9e0ac068af308b6a99e296a2b5d34a7` with mapped `isoquant_lib/barcode_calling/` sources (`callers/curio.py`, `indexers/base.py`, `common.py`, `umi_filtering.py`) directly integrated on the locked critical execution path (`anchors.py`, `families.py`, `pipeline.py`).
- **Provenance Mapping**:
  - `authoring/bme-239-naturecommun-a-spatial-long-read-a/PROVENANCE.md` (`6,166` bytes) documents exact 2025 venue/DOIs and maps Paper Figures/Methods sections to upstream repository files and benchmark extensions.
- **Day-1 Anonymity & Leak Hygiene (`tasks/bme-239-naturecommun-a-spatial-long-read-a/`)**:
  - Removed host-generated stale `tests/__pycache__/` (`.pyc` files had embedded host paths).
  - Full-tree scan across every file in `tasks/bme-239-naturecommun-a-spatial-long-read-a/` confirmed **zero symlinks**, **zero provenance leaks** (paper title, authors, venue, DOIs, URLs, upstream repo/tool names), and **zero anonymity leaks** (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`, `spark-7873`, `labdata`, `/data/shared`, domestic mirror URLs).

---

## 3. Final Output Artifacts

- `authoring/bme-239-naturecommun-a-spatial-long-read-a/C-FINAL-DGX.json`
- `authoring/bme-239-naturecommun-a-spatial-long-read-a/C-FINAL-REPORT.md`
