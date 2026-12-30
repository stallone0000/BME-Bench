# Role C Independent Engineering, Real-Systems & Anonymity Audit (Round 3)

- **Task ID**: `bme-220-bioinformati-protmamba-a-homology`
- **Theme / Stack**: `T05_CSB` / `compbio-gpu` (offline CPU execution, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`)
- **Verdict**: **`ready_for_luna`**
- **Audit Score**: **`97 / 100`**
- **Real Defects**: **0**

---

## 1. Strict Full-Text 2025–2026 Paper & Official Repo Verification

| Check | Status | Evidence |
|---|---|---|
| Publication year (`2025–2026`) | PASS | `seed_spec.json` confirms `pub_year = 2025`, *Bioinformatics*, DOI `10.1093/bioinformatics/btaf348`. |
| Full-text `paper.txt` (`>= 14,000` chars) & valid `paper.pdf` | PASS | `paper.txt` = **73,327 chars**; `paper.pdf` = **4,746,931 bytes**, valid PDF 1.5 (`%PDF-1.5`), **22 pages** verified via `pdfinfo`. |
| `PROVENANCE.md` section-to-repo mapping | PASS | Maps §§2.1–2.3, §3.1, §3.2, §§3.3–3.4, §4 and Figs. 1–18 to exact upstream files/line ranges (`ProtMamba_ssm/{utils,fim,modules,dataloaders,trainer}.py`) and explicitly separates vendored upstream operators from Round 1–3 numerical storage extensions. |
| `upstream-repo/` pinned `head_sha` | PASS | `git -C upstream-repo rev-parse HEAD` = `4dfb7e199542a88babbc4f6b724b09dad8eeacbb` (matches `seed_spec.json` and `PROVENANCE.md` verbatim; remote `https://github.com/bitbol-lab/protmamba-ssm`). |
| Substantive upstream code on critical execution path | PASS | Direct line-level comparison confirms `environment/core/utils.py` (32/33 substantial lines), `core/fim.py` (75/83 substantial lines), and `core/modules.py` (12/39 substantial lines) vendor upstream `ProtMamba_ssm` vocabulary/tokenizer, `SegmentBatch`/`SpanBatch` FIM relocation, and `PositionBlock` concatenated token+position embedding front end. `verify_b.py` enforces frozen SHA-256 checksums plus live spy wrappers and passthrough perturbation probes; `ctrl2_standalone_bypass` fails **0.0** (7/42 pass, 0/7 integration). |

---

## 2. Day-1 Anonymity & Zero Provenance Leak Audit

- **Regex leak scan across all 14 files in `tasks/bme-220-bioinformati-protmamba-a-homology/`**: Zero matches for paper title, authors (`Sgarbossa`, `Malbranke`, `Bitbol`), venue (`Bioinformatics`), DOI (`10.1093`, `btaf348`, `10.1101`), bioRxiv/arXiv IDs (`2024.05.24`, `595730`), GitHub/GitLab URLs, `mamba_ssm`, local usernames (`zhousongtang`, `shiqilong`, `hongyisen`, `stallone`), hostname (`spark-7873`), group (`labdata`), `/data/shared`, or domestic mirror URLs (`pypi.tuna`, `mirrors.tuna`, `tsinghua.edu`, `hf-mirror`). The only `http://` strings are standard Apache 2.0 license URLs inside `environment/LICENSE`.
- **`PUBLIC-HANDOFF.md` integrity**: All 10 public files match their SHA-256 checksums (`sha256sum -c` = 10/10 `OK`).
- **`task.toml` compliance**: `author_name = "BME-Bench"`, `difficulty = "hard"`, `category = "T05_CSB"`, no `[verifier.environment]` section, `verifier.timeout_sec = 600.0`, `agent.timeout_sec = 3600.0`, `cpus = 2`, `memory_mb = 4096`, `gpus = 0`.
- **No stray files or symlinks**: Exactly 14 regular files inside `tasks/bme-220-bioinformati-protmamba-a-homology/`.

---

## 3. Real-BME-Systems Authenticity & Container Hygiene

- **Authentic domain computation**: Combines upstream alignment-free homologous protein sequence serialization (gap stripping, lowercase insertion promotion, `<cls>`/`<eos>`/numbered `<mask-1..5>` fill-in-the-middle span relocation, row-local position restoration, and half-width token+position embedding concatenation) with offline 2-precision causal recurrent activation compression (`N <= 16,384`, 12 coupled lanes across 6 pairs, 36 preview + 36 full + 6 shared downstream state dimensions, fixed 19-byte/tile lane archive format with signed 4-bit nibbles and up to 4 strictly increasing half-bit refinements, staggered 12-lane pooled delayed cache queries `Dp`/`Dq`, checkpoint switches `K`, chain handoffs `h[t]`, and `L_inf <= 1.56` state excursion constraints).
- **Container & offline determinism**: `environment/Dockerfile` builds from authorized `bmebench-base-compbio-gpu:arm64`, keeps default `root` user, pins `OPENBLAS/OMP/MKL/TORCH_NUM_THREADS=2`, runs 100% offline with zero network dependencies, and peaks at `700,304 KiB` (`0.67 GiB <= 3.0 GiB`).
- **Oracle cleanliness**: `solution/solve.sh` and `solution/kernel.cpp` contain zero references to `/tests/`, no hardcoded fixtures, and solve the general problem via a clean 13-state Riccati backward value-to-go + 6-pair width-448 beam search + 3-step discrete continuation + bucketed 3+3 meet-in-the-middle join + online dual price controller.

---

## 4. Anti-Shortcut, Fairness & Discrimination Gate

- **Anti-shortcut & anti-recipe**: Neither `instruction.md` nor `environment/CONTRACT.md` leaks any solver architecture (no mention of Riccati backward pass, 13-state beam search, continuation lookahead, 3+3 meet-in-the-middle join, or dual price updates). The combinatorial discrete quantization problem over 78 coupled causal state dimensions across up to 16,384 tokens is non-convex and non-fuzzable.
- **Role B discrimination controls (`b-controls/r3/`, verified directly from JSON receipts)**: All **11/11** wrong controls across 5 distinct architectures fail with `reward = 0.0`:
  - `ctrl1_nop`: `5/42` pass (`reward = 0.0`).
  - `ctrl2_standalone_bypass`: `7/42` pass (`0/7` integration, `reward = 0.0`).
  - `ctrl3_decoupled_static`: `11/42` pass (`0/12` regimes, `reward = 0.0`).
  - `ctrl4_r2_winner_alt_beam` (archived Round-2 winning strategy, `ctrl6e` 2-pass alt pair beam `W=384`): `26/42` pass, fails **all 12/12** hidden regimes across all 4 groups and 4/6 suite means (`Switch`, `Preview`, `Full`, `Shared`).
  - `ctrl5` through `ctrl5g` (7 tuned variants of a strong C++/OpenMP 8-token coupled-pair beam `W=256..400` + deduplicated 3+3 meet-in-the-middle join `M=20..24`, including handoff-ramp variant): `26/42` to `30/42` pass; every variant fails across all 4 hidden regime groups and at least 3/6 suite ceilings (`reward = 0.0`).
- **Fair oracle headroom**: Across Role B's 12 independent blind regimes (mean moved density `0.11316 ∈ [0.10, 0.12]`), oracle achieves **`17.50%–21.20%`** headroom on all 6 suite ceilings (`Switch` `19.82%`, `Preview` `19.81%`, `Full` `21.20%`, `Shared` `18.63%`, `Moved` `19.00%`, `Handoff` `17.50%`), `13.94%–23.82%` on max-family ceilings, and `19.96%` on peak excursion (`1.2487 <= 1.56`).

---

## 5. Ground-Truth Spot-Check (`tests/verify_b.py` vs `environment/CONTRACT.md`)

1. **Sequence serialization & index sets (`M`, `K`, `h[t]`)**: Verified `ref_pack_and_meta()` (`verify_b.py` L75–180) matches `CONTRACT.md` verbatim — `<cls>=0` at pos `0`, marker `33+idx` at pos `a+1`, `<eos>=2` at pos `0` only when spans exist, `M` contains the token immediately preceding each appended residue (starting at each block's appended marker, excluding the last residue of a block), `K` deduplicates tile ends `31, 63, ..., N-1` union chain ends, and `h[t]` assigns `4.0` to each chain's final token and `1.0` to up to 3 preceding tokens within that chain.
2. **Binary 19-byte archive validation & exact-integer rules**: Verified `decode_and_validate_archive()` (`verify_b.py` L187–255) matches `CONTRACT.md` verbatim — `ceil(N/32)*12*19` length, tile-major then lane `0..11`, signed two's-complement 4-bit nibbles (even=low, odd=high), little-endian 24-bit refinement word (`k <= 4`, strictly increasing 5-bit offsets `< live_in_tile`, zero high bits above `3+5k`), zero unused padding nibbles/refinements, `floor(X) <= Q <= ceil(X)`, and exact-integer `X == floor(X)` forbidding refinement and requiring `Q == X`.
3. **Causal recurrence, pooled delayed cache clocks (`Dp`/`Dq`), ceilings & spy-hook fairness**: Verified `replay_and_score()` (`verify_b.py` L258–337) implements the exact float64 recurrences for `U, V, R, Z, Y`, `Dp = {27, 43, ...}`, `Dq = {35, 51, ...}`, `/ sqrt(12)` pooling before squaring, all 6 suite and family ceilings matching `CONTRACT.md` to every digit, and fair pre-import + by-value monkeypatching of `core.utils.tokenizer` and `core.modules.calibrate` so compliant candidate implementations using any valid import style pass cleanly.

---

## 6. Verified Native Harbor 0.28.0 Receipts (No Redundant Re-Run Required)

Both native Harbor 0.28.0 jobs ran after the final task freeze (`2026-12-30 21:04` vs latest task file `20:50:57`) with identical `task_checksum = 0cc2085df9f43703cde0035c525d0c3f6b604d220d30c5be221ab9ecf16441a7`:

| Run | Trial Dir | `reward.txt` | `exception_info` | `reward_valid` | Cases Passed | Verifier Time | Peak RSS |
|---|---|---:|---|---|---:|---:|---:|
| **Oracle** | `bme-220-bioinformati-protmamba-a-homology-oracle/bme-220-bioinformati-protmamba-a__2smbHkY` | **`1.0`** | `null` | `true` | **`42/42`** | `34.77s` (`17.2×` headroom vs `600s`) | `700,304 KiB` (`0.67 GiB`) |
| **NOP** | `bme-220-bioinformati-protmamba-a-homology-nop/bme-220-bioinformati-protmamba-a__ezemLtn` | **`0.0`** | `null` | `true` | `5/42` | `0.12s` | `511,232 KiB` (`0.49 GiB`) |

---

## Final Decision

All mandatory authenticity, provenance, anonymity, fairness, anti-shortcut, baseline discrimination, and native Harbor 0.28.0 receipt gates pass with **0 defects** and **score = 97/100**. Approved **`ready_for_luna`**.
