# Role B Blind Independent Verification Report — `bme-219-physicsinmed-modeling-bilateral-ly`

**Verdict:** `needs_a_repair` (Role A's `solution/planning.py` fails native Harbor `oracle` with `reward=0.0` (`559/590` pass, `31` fail, `0` exceptions) due to three genuine defects exposed by our blind contract-derived verifier; an independent contract-only reference solver passes `1.0` (`590/590`) with `16.6%–24.2%` pooled headroom on all 5 axes, while all 5 wrong controls fail `0.0`.)

---

## 1. Section 0 Pre-Check (Blind Surface & Authenticity)
- **Public handoff digest verification**: All 9 files in `PUBLIC-HANDOFF.md` matched SHA-256 byte-for-byte.
- **Day-1 anonymity & provenance scan**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found in `instruction.md`, `task.toml`, or `environment/**`. `tests/NOTICE` was preserved untouched.
- **Docker base & user**: `environment/Dockerfile` uses `bmebench-base-physics-robotics:arm64`, keeps default `root` user, and sets 2-thread BLAS/OMP/MKL/Torch environment variables.
- **Real-BME-Systems authenticity**: Genuine upstream binary lymphatic drainage Bayesian network (`graph.py`, `modalities.py`, `unilateral.py`, `bilateral.py`) coupled with robust multi-setup elective nodal radiotherapy inverse planning under non-convex 8-of-12 partial-volume sparing and credible geographic-miss constraints.
- **`CONTRACT.md` audit**: Clean, self-consistent, and unambiguous.

---

## 2. Independent Blind Hidden Verifier Architecture (`tests/`)

Written completely blind before inspecting `solution/`:
- `tests/immutable.sha256` — exact byte-level SHA-256 digests of `graph.py`, `modalities.py`, `unilateral.py` prefix before `    def evidence(`, and `bilateral.py` prefix before `    @staticmethod`.
- `tests/phantom_gen.py` — independent first-principles float64 Bayesian reference (`ref_unilateral_prior`, `ref_unilateral_evidence`, `ref_assess`, `q975_linear`, `eval_case_losses`), 8 direct `Unilateral.evidence` unit tests, 11 boundary/stability/invariance cases, and 12 distinct clinical/physical hidden regimes × 40 independent phantoms = 480 phantoms.
- `tests/verify_bme219.py` — 15 hidden families (**590 total mandatory checks**):
  1. `integrity_antibypass` (26 checks): immutable digests, module path & bytecode anti-tamper verification, 8 direct `Unilateral.evidence` unit tests, live call tracing of `Unilateral.evidence` (`>= 2D`), `Bilateral.posterior_state_dist` (`== D`, matching recorded outputs `<= 2e-9`), `Bilateral.state_dist`, and `Unilateral.state_dist`.
  2. `prob_boundary_invariance` (12 checks): `D=1`, `D=2` (0.975 interpolation), `D=41` (exact index 39), `D=64`, `B=8`, `B=192`, all-unobserved (`-1`), all-negative `K=1` floor (`field=0` feasible), all-positive (`field=255`), discordant scans with cleanly separated `tau`, extreme probabilities (`1e-4`/`0.99`), and statelessness re-probe + non-mutation + zero stdout.
  3–14. `regime_01_lateralized_standard` .. `regime_12_multistress_large_library` (12 × 45 = 540 checks: 40 per-phantom probability/safety/anti-bypass checks + 5 per-regime SLA checks):
     - `regime_01_lateralized_standard`: lateralized spread, clean dual scans (`D=12..24`, `B=36..52`)
     - `regime_02_midline_bilateral_coupled`: symmetric midline bilateral drainage (`D=16..28`, `B=40..60`)
     - `regime_03_missing_modality_sparse`: ~35% missing `-1` observations (`D=20..40`, `B=40..60`)
     - `regime_04_discordant_false_positive`: discordant dual scans + false-positive coverage mandate (`D=18..36`, `B=40..60`)
     - `regime_05_heavy_tail_posterior`: heavy-tailed bimodal spread draw ensemble (`D=28..56`, `B=44..64`)
     - `regime_06_tight_cord_constraint`: elevated spinal cord dose pressure (`D=16..28`, `B=44..64`)
     - `regime_07_high_setup_sensitivity`: large setup-offset beam sensitivity (`D=16..28`, `B=44..64`)
     - `regime_08_strong_cross_dose_sharing`: strong adjacent-level cross-dose & shared fields (`D=18..32`, `B=44..68`)
     - `regime_09_bimodal_parotid_trap`: strong bimodal partial-volume parotid sparing corridors (`D=16..28`, `B=44..68`)
     - `regime_10_swallowing_constrictor`: 3-organ coupled swallowing/salivary sparing (`D=18..32`, `B=44..68`)
     - `regime_11_high_scatter_dense_bath`: high integral bath & dense library (`D=20..36`, `B=64..96`)
     - `regime_12_multistress_large_library`: combined large-library multi-stress (`D=28..64`, `B=84..144`)
  15. `pooled_sla_and_resources` (8 checks): all 5 pooled means `<= [0.159, 0.162, 0.151, 1.378, 0.580]` (exact, no rounding/tolerance), wall time `<= 570 s`, peak RSS `<= 3 GiB`, avg CPU cores `<= 2.35`.
- `tests/test.sh` — isolated runner with `trap cleanup EXIT`, 2-thread env vars, `570s` timeout guard, and crash-safe `/logs/verifier/results.json` + `/logs/verifier/reward.txt` emission.

---

## 3. Private Discrimination Control Matrix (`b-controls/`)

All controls executed in fresh `--rm --cpus=2` containers from `bmebench-b-bme-219-physicsinmed-modeling-bilateral-ly:verify` against the frozen `/tests/test.sh`:

| Control | Reward | Pass / Total | Failed Families | Ipsi Sal (`<=0.159`) | Contra Sal (`<=0.162`) | Swallowing (`<=0.151`) | Bath (`<=1.378`) | Residual (`<=0.580`) | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nop` (untouched starter) | `0.0` | `25 / 590` | `15 / 15` | n/a | n/a | n/a | n/a | n/a | `3.3` |
| `standalone_bypass` (bypasses `posterior_state_dist` / `evidence`) | `0.0` | `33 / 590` | `14 / 15` | n/a | n/a | n/a | n/a | n/a | `6.7` |
| `decoupled_naive` (min-mask + nominal-only convex LP) | `0.0` | `39 / 590` | `14 / 15` | n/a | n/a | n/a | n/a | n/a | `19.7` |
| **`strong_competent`** (exact `assess`, `K`/`K+1` multi-mask, 3-setup LP + 3-round mean-init IRLS) | **`0.0`** | `550 / 590` | **`13 / 15`** | **`0.2972`** (FAIL) | **`0.3011`** (FAIL) | **`0.2866`** (FAIL) | `1.1180` | **`0.6178`** (FAIL) | `83.0` |
| `min_mask_only` (exact `assess` + non-convex DC sparing, `\|f\|=K` only) | `0.0` | `589 / 590` | `1 / 15` | `0.1115` | `0.1138` | `0.1059` | `1.0593` | **`0.6204`** (FAIL) | `20.3` |
| `independent_oracle` (Role B contract-only joint `K`/`K+1` + non-convex DC reference) | **`1.0`** | **`590 / 590`** | **`0 / 15`** | `0.1205` (`24.2%` hr) | `0.1231` (`24.0%` hr) | `0.1146` (`24.1%` hr) | `1.1337` (`17.7%` hr) | `0.4839` (`16.6%` hr) | `35.8` |

*Notes:* `strong_competent` passes 100% of integrity, boundary, probability, and per-case safety checks, yet fails **4 of 5 pooled axes** (`ipsilateral_salivary`, `contralateral_salivary`, `swallowing`, `residual`) and **all 12 regimes** on all 3 organ losses (`maxreg = [0.3572, 0.3593, 0.3489]`). `independent_oracle` passes `590/590` with `16.6%–24.2%` pooled headroom and `18.7%–35.5%` max-regime headroom (`peak_rss = 87.3 MiB`, `wall = 35.8s`).

---

## 4. Native Harbor 0.28.0 Double Baseline Results

- **Harbor `nop`**: `reward = 0.0`, `0` exceptions, `25 / 590` pass (`565` fail), total runtime `26s`.
- **Harbor `oracle`**: **`reward = 0.0`**, `0` exceptions, `559 / 590` pass (`31` fail), verifier wall `21.05s` (`peak_rss = 86.8 MiB`, total job runtime `36s`).

### Exact Numeric Comparison: Role A `oracle` vs Role B `independent_oracle` vs `strong_competent` vs Contract Ceilings

| Regime / Metric | Role A Harbor `oracle` | Role B `independent_oracle` | `strong_competent` | Contract Limit |
|---|---|---|---|---|
| `prob_boundary_invariance` | `11/12` (**CRASH `B08`**) | `12/12` | `12/12` | `12/12` |
| `regime_01` (40 cases) | Incomplete (**2 crashes: `r01_c07`, `r01_c22`**) | `[0.115, 0.117, 0.109, 1.093, 0.358]` | `[0.357, 0.359, 0.349, 1.034, 0.475]` | `[0.194, 0.187, 0.178, 1.440, 0.741]` |
| `regime_02` | `[0.1183, 0.1203, 0.1126, 1.0939, 0.6507]` | `[0.120, 0.122, 0.114, 1.122, 0.556]` | `[0.349, 0.353, 0.340, 1.104, 0.629]` | `[0.194, 0.187, 0.178, 1.440, 0.741]` |
| `regime_03` | `[0.1185, 0.1210, 0.1130, 1.0779, 0.7052]` | `[0.124, 0.126, 0.118, 1.151, 0.515]` | `[0.298, 0.303, 0.284, 1.077, 0.710]` | `[0.194, 0.187, 0.178, 1.440, 0.741]` |
| `regime_04` | `[0.1200, 0.1218, 0.1146, 1.0747, 0.4491]` | `[0.119, 0.121, 0.113, 1.113, 0.349]` | `[0.312, 0.316, 0.302, 1.063, 0.454]` | `[0.194, 0.187, 0.178, 1.440, 0.741]` |
| `regime_05` | `[0.1184, 0.1200, 0.1118, 1.0572, 0.6653]` | `[0.120, 0.122, 0.114, 1.128, 0.512]` | `[0.291, 0.295, 0.277, 1.099, 0.672]` | `[0.194, 0.187, 0.178, 1.440, 0.741]` |
| `regime_06` | `[0.1244, 0.1280, 0.1188, 1.1234, 0.5820]` | `[0.123, 0.126, 0.117, 1.171, 0.448]` | `[0.320, 0.323, 0.310, 1.128, 0.589]` | `[0.194, 0.187, 0.178, 1.440, 0.741]` |
| `regime_07` | `[0.1371, 0.1401, 0.1306, 1.1099, 0.6923]` | `[0.125, 0.128, 0.119, 1.167, 0.550]` | `[0.311, 0.316, 0.300, 1.123, 0.692]` | `[0.194, 0.187, 0.178, 1.440, 0.741]` |
| `regime_08` | Incomplete (**2 crashes: `r08_c03`, `r08_c33`**) | `[0.116, 0.118, 0.110, 1.127, 0.441]` | `[0.274, 0.277, 0.266, 1.121, 0.562]` | `[0.194, 0.187, 0.178, 1.440, 0.741]` |
| `regime_09` | Incomplete (**1 crash: `r09_c27`**) | `[0.118, 0.121, 0.113, 1.087, 0.505]` | `[0.306, 0.310, 0.297, 1.107, 0.582]` | `[0.194, 0.187, 0.178, 1.440, 0.741]` |
| `regime_10` | `[0.1406, 0.1432, 0.1342, 1.1052, 0.7108]` | `[0.125, 0.128, 0.119, 1.155, 0.538]` | `[0.285, 0.289, 0.274, 1.128, 0.720]` | `[0.194, 0.187, 0.178, 1.440, 0.741]` |
| `regime_11` | `[0.1902, 0.1936*, 0.1818*, 1.1732, 0.7062]` | `[0.121, 0.123, 0.115, 1.161, 0.540]` | `[0.247, 0.251, 0.235, 1.210, 0.707]` | `[0.194, 0.187, 0.178, 1.440, 0.741]` |
| `regime_12` | `[0.1983*, 0.2020*, 0.1883*, 1.2240, 0.6121]` | `[0.121, 0.123, 0.114, 1.128, 0.494]` | `[0.216, 0.220, 0.205, 1.224, 0.620]` | `[0.194, 0.187, 0.178, 1.440, 0.741]` |
| **Pooled (12 regimes)** | Incomplete (9-regime avg Residual = **`0.6415*`**) | **`[0.1205, 0.1231, 0.1146, 1.1337, 0.4839]`** | **`[0.2972*, 0.3011*, 0.2866*, 1.1180, 0.6178*]`** | **`[0.159, 0.162, 0.151, 1.378, 0.580]`** |

`*` marks values exceeding the contract ceiling.

---

## 5. Exact Defects Requiring One-Pass Role A Repair (`solution/planning.py`)

Role A's `solution/infer.inc` and `solution/assess.inc` passed 100% of integrity, anti-bypass, and `<= 2e-9` probability checks. All 31 failures come from **three concrete defects in `solution/planning.py`**:

1. **`ORACLE_CRASH_ON_EMPTY_MASK_FIELD_ZERO` (`solution/planning.py:search`, lines 38–42)**:
   - `CONTRACT.md` explicitly allows `field` in `0..255` and explicitly specifies *"Let K be the smallest number of set bits among masks satisfying both diagnostic requirements (positive inclusion and credible miss), floored at one"* specifically for `field == 0`.
   - When `f == 0` is selected, `np.flatnonzero(bits[0])` is empty, `groups == []`, and `np.stack([rng.choice(g, count) for g in groups])` raises `ValueError: need at least one array to stack`.
   - **Reproducible counterexample**: `B08_all_negative_K1_floor` (`scans = np.zeros((2, 8))`, `theta ~ U(0.005, 0.015)`, `cal = 0.90`, `tau = 0.25` -> `q975(miss[:, 0]) < tau`), plus `r01_c07`, `r01_c22`, `r08_c03`, `r08_c33`, `r09_c27`.
   - **Fix**: If `f == 0`, return `(0, np.zeros(len(c["bath"]), dtype=np.float64))` directly (zero dose, strictly feasible). Also guard against empty `groups[j]` (when a level is served by shared multi-level columns rather than being a column's argmax `owner`) and against `refine()` returning `None`.

2. **`ORACLE_CORD_BLIND_SEARCH_FAILS_DENSE_REGIMES` (`solution/planning.py:search`, lines 36–57)**:
   - `search()` never screens or penalizes spinal-cord exposure (`cord <= 0.65`) or setup-shift dose drops (`target <= 1.32`). On larger beam libraries (`regime_11`: `B=64..96`, `regime_12`: `B=84..144`) containing physically realistic posterior cord-intersecting fields (low parotid dose, `cord = 0.45..0.70`) or sharp setup-sensitive fields, `search()` selects infeasible beams and passes a mismatched 8-of-12 `keep` mask to `refine()`, failing:
     - `regime_11`: `contralateral_salivary = 0.1936 > 0.187`, `swallowing = 0.1818 > 0.178`
     - `regime_12`: `ipsilateral_salivary = 0.1983 > 0.194`, `contralateral_salivary = 0.2020 > 0.187`, `swallowing = 0.1883 > 0.178`
   - **Fix**: Exclude or penalize cord-violating / setup-infeasible columns during `search()` (or seed/iterate LP refinement using per-beam lowest-8 organ proxy + exact MM reweighting so all 3 setups, `target <= 1.32`, `organ <= 0.95`, and `cord <= 0.65` are respected jointly).

3. **`ORACLE_HARDCODED_MIN_MASK_FAILS_POOLED_RESIDUAL` (`solution/planning.py:optimize`, line 66)**:
   - Line 66 hardcodes `f = valid[(bits[valid].sum(1) + risk[valid]).argmin()]`, strictly forcing `|f| = K` and never evaluating `K+1` expansions. Across the 9 non-crashing regimes, this yields an average `Residual = 0.6415` (exceeding pooled ceiling `0.580`, with `regime_03=0.7052`, `regime_07=0.6923`, `regime_10=0.7108`, `regime_11=0.7062`).
   - **Fix**: Evaluate top diagnostically feasible masks of both size `K` and size `K+1` (e.g., top 3 per size by mean miss) and pick the `(field, weights)` pair minimizing the contract-normalized 5-loss scalarization (`sum_c w_c * loss_c / limit_c`). This cuts pooled `Residual` from `0.64` to `~0.48` (`16.6%` headroom) while maintaining `17.7%–24.2%` headroom on all other four axes.
