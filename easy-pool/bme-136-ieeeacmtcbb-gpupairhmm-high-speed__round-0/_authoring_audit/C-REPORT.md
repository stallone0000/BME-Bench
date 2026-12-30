# Role C independent audit

**ready_for_luna · 96/100 · zero blocking or outstanding defects**

Task `bme-136-ieeeacmtcbb-gpupairhmm-high-speed`, T05_CSB, compbio-gpu. This review supersedes the earlier fairness rejection. All 14 public handoff hashes and all five frozen verifier hashes match the reviewed task.

## 1. Paper and official repository

- The seed gives publication year 2026. [PubMed PMID 41576120](https://pubmed.ncbi.nlm.nih.gov/41576120/) confirms the journal publication and DOI 10.1109/TCBBIO.2026.3657252. The linked local full text is the November 2024 v1 preprint of that article, as disclosed in PROVENANCE.md. The PDF parses as eight pages and the text contains 42,233 characters. Section references use the supplied preprint.
- The paper identifies the same GitHub project as the checkout origin. The working tree is clean and HEAD matches the seed exactly at `3965d2d3313682532ebb53cceec4876cb4da7b24`.
- PROVENANCE.md maps II.A equations 1–4 to state updates, quality coefficients and emissions, and III.A–C to warp communication and partition dispatch. I compared the upstream LambdaArray and coalesced emission construction in pairhmm_kernels.cuh around lines 2155 and 2368–2464 with the live specialization. Both directions consume the five-letter table. The two-sided boundaries, extension counts and planning budgets are disclosed benchmark extensions.

## 2. Authenticity and execution

- main.cu interns the planned fragments, orders their GPU jobs, converts DNA, launches both directional kernels and joins each read and candidate. The device uses lane shuffles, position-specific emissions and a warp reduction. The grader checks intermediate records and complete likelihoods against an independent CPU calculation. This requires real sequencing computation and joint placement decisions.
- The Dockerfile uses the seed-authorized bmebench-base-compbio-gpu:arm64. Local image inspection confirmed arm64 and default root. Compose reserves one NVIDIA GPU. Fixed seeds, local compilation and local data support offline execution. The manual network-disabled replay reproduced all 245 oracle case records. Harbor's host-side cost lookup fallback is outside grading.
- The container allocation is 4096 MB. The separate engine rule caps sampled combined usage at 3,145,728 KiB. Oracle recorded 108,960 KiB host plus 172 MiB GPU, or 285,088 KiB. Replay cgroup peak was 568,565,760 bytes. Sampling has limited visibility between polls. The public contract describes this limitation.
- solve.sh invokes the local installer. The three solution fragments supply state updates, joining and panel planning, with no test access or hidden lookup. The public path model specifies the required quantities while leaving their implementation and optimization open.

## 3. Anonymity

The whole task scan found no listed usernames, host, group, local path or mirror strings. The instruction and environment contain no paper title, named authors, venue, DOI, preprint ID or repository URL. The only URLs are Apache license links. There is no root README. task.toml uses BME-Bench and has no verifier.environment table.

## 4. Native receipts and controls

I read the two existing jobs under `synth/b-verify-jobs/<task-id>-{oracle,nop}`. Both job locks identify Harbor 0.28.0 and both trials share the task digest. Each trial result has null exception_info, valid reward and agreement with verifier/reward.txt. No Harbor rerun was needed.

| Trial suffix | Reward | Passed | Failed | Numerical checks executed | Budget checks executed |
|---|---:|---:|---:|---:|---:|
| Oracle Rvq4AEW | 1.0 | 245 | 0 | 180 | 65 |
| Nop GBukkzA | 0.0 | 26 | 219 | 180 | 65 |

Both results.json files contain 245 distinct family and check pairs with measured errors or ratios. The 60 panels span 12 regimes. I regenerated the panels and checked quality lengths and ranges.

I checked the raw controls in b-controls/independent2 against B-REPORT.md. The standalone replacement scored 0.0 at the fixed main.cu digest check. Its failed rows are placeholders. The strong planner explores three frequency exponents and five imbalance penalties with coordinate descent. It passed all 180 numerical checks and failed 45 budget checks across all 12 regimes. The previous winner's planner matches recheck/competent.inc byte for byte. It passed all 180 numerical checks and failed 51 budget checks across all 12 regimes. Both scored 0.0. Midpoint placement also scored 0.0.

## 5. Fairness and ground truth

1. **Seam ownership.** In reference.cpp the reverse sweep closes insertions in the current column before exporting predecessor weights. Only diagonal and deletion moves cross the seam. The D-to-D transition adds one weighted extension. Virtual starts enter the right total via row-zero D. This matches Required device data.
2. **Endpoints and scale.** The forward total sums M and I at the final read position in every column. The unsplit check divides evidence by full candidate length before log10 and divides weighted extensions by raw evidence. Only valid rows and totals are tested. Finiteness, nonnegativity and the separate raw and answer tolerances match Binary grading.
3. **Work accounting.** verify.py deduplicates literal strings separately per side. Descending groups use the length at index i minus i modulo four as the maximum's index. Only present warps contribute. The verifier weights idle work by total read length, divides by F+G and uses 2V for storage. All ten ceilings match the contract and use inclusive integer comparisons on sums.

The minimum headroom recomputed across 65 oracle ratios is 21.99%. Precision replay leaves over 99.99% of each numerical tolerance. Build and engine times were 7.36 and 2.01 seconds against 240 and 120 seconds. The verifier allows 600 seconds. Planning scores use work counts with no speed ranking.

Both prior findings are resolved. The contract now discloses build and sampled memory limits. The conditional static assertion and local identifier regression controls each pass 245/245. Source screening remains lexical and memory accounting sampled, which limits assurance against adversarial native code and transient peaks. Neither limitation invalidates the observed results.
