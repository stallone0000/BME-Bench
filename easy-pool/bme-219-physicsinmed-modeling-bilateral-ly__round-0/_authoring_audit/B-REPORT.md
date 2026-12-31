# Role B Blind Independent Verification Report — `bme-219-physicsinmed-modeling-bilateral-ly`

**Verdict:** `ready_for_c` — Following Role A's repair of `solution/planning.py`, the frozen blind independent verifier (`tasks/bme-219-physicsinmed-modeling-bilateral-ly/tests/`, **590 checks across 15 families**) passes native Harbor 0.28.0 `oracle` with **`reward = 1.0`** (`590/590` pass, `0` exceptions, **`18.10%–20.57%` pooled headroom** across all 5 continuous SLAs, **`19.00%–31.74%` max-regime headroom**, `wall_sec = 121.31s` / `4.95×` below `600s` timeout even under host load ~39, `cpu_sec = 97.08s`, `peak_rss = 86.52 MiB`) and rejects native Harbor `nop` with **`reward = 0.0`** (`25/590` pass, `0` exceptions). All 5 independent wrong controls fail `0.0`, while Role B's independent contract-only oracle passes `1.0` (`590/590`).

---

## 1. Section 0 Pre-Check (Blind Surface & Authenticity)
- **Public handoff digest verification**: All 9 files in `PUBLIC-HANDOFF.md` (`environment/CONTRACT.md`, `environment/Dockerfile`, `environment/bilateral.py`, `environment/graph.py`, `environment/modalities.py`, `environment/smoke.py`, `environment/unilateral.py`, `instruction.md`, `task.toml`) match their SHA-256 digests byte-for-byte.
- **Day-1 anonymity & provenance scan**: Zero paper titles, author names, venues, DOIs, arXiv/GitHub URLs, local usernames, hostnames, internal paths, or mirror URLs found across `instruction.md`, `task.toml`, `environment/**`, and `tests/**` (with the required MIT attribution preserved untouched in `tests/NOTICE` outside the agent workspace).
- **Docker base & user**: `environment/Dockerfile` uses `bmebench-base-physics-robotics:arm64`, keeps the default `root` user, and sets 2-thread BLAS/OMP/MKL/Torch environment variables.
- **Real-BME-Systems authenticity**: Genuine upstream binary lymphatic drainage Bayesian network (`graph.py`, `modalities.py`, `unilateral.py`, `bilateral.py`) coupled with robust multi-setup elective nodal radiotherapy inverse planning under non-convex 8-of-12 partial-volume sparing and credible geographic-miss constraints.
- **`CONTRACT.md` & hidden-case margin audit**: Clean, self-consistent, and unambiguous. Independent audit confirmed `immutable.sha256` matches `/workspace` 100%, all 491 hidden cases (11 boundary + 480 regime phantoms) have non-empty feasible mask sets (`field == 0` feasible in 6 cases), and `min |q975(miss) - tau| = 3.685e-07` (> 180× the `2e-9` probability tolerance).

---

## 2. Independent Blind Hidden Verifier Architecture (`tests/`)

Designed and frozen strictly from `environment/CONTRACT.md` before inspecting `solution/`:
- `tests/immutable.sha256` — exact byte-level SHA-256 digests of `graph.py`, `modalities.py`, `unilateral.py` prefix before `    def evidence(`, and `bilateral.py` prefix before `    @staticmethod`.
- `tests/phantom_gen.py` — independent first-principles float64 Bayesian reference (`ref_unilateral_prior`, `ref_unilateral_evidence`, `ref_assess`, `q975_linear`, `eval_case_losses`), 8 direct `Unilateral.evidence` unit tests, 11 boundary/stability/invariance cases, and 12 distinct clinical/physical hidden regimes × 40 independent phantoms = 480 phantoms.
- `tests/verify_bme219.py` — 15 hidden families (**590 total mandatory checks**):
  1. `integrity_antibypass` (26 checks): immutable digests, module path & live bytecode anti-tamper checks, 8 direct `Unilateral.evidence` unit tests, live call tracing of `Unilateral.evidence` (`>= 2D`), `Bilateral.posterior_state_dist` (`== D`, matching recorded outputs `<= 2e-9`), `Bilateral.state_dist`, and `Unilateral.state_dist`.
  2. `prob_boundary_invariance` (12 checks): `D=1`, `D=2` (0.975 interpolation), `D=41` (exact index 39), `D=64`, `B=8`, `B=192`, all-unobserved (`-1`), all-negative `K=1` floor (`field=0` feasible), all-positive (`field=255`), discordant scans with separated `tau`, extreme probabilities (`1e-4`/`0.99`), and statelessness re-probe + non-mutation + zero stdout.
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
- `tests/test.sh` — isolated runner (`chmod +x`) with `trap cleanup EXIT`, 2-thread env vars, `570s` timeout guard, and crash-safe `/logs/verifier/results.json` + `/logs/verifier/reward.txt` emission.

---

## 3. Private Discrimination Control Matrix (`b-controls/`)

All 6 controls freshly re-executed against the exact frozen `/tests/test.sh` in fresh `--rm --cpus=2` containers from `bmebench-b-bme-219-physicsinmed-modeling-bilateral-ly:verify` (subsequently removed via `docker rmi -f`):

| Control | Reward | Pass / Total | Failed Families | Ipsi Sal (`<=0.159`) | Contra Sal (`<=0.162`) | Swallowing (`<=0.151`) | Bath (`<=1.378`) | Residual (`<=0.580`) | Wall / CPU (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nop` (untouched starter) | **`0.0`** | `25 / 590` | `15 / 15` | n/a | n/a | n/a | n/a | n/a | `26.9 / 19.7` |
| `standalone_bypass` (bypasses `posterior_state_dist` / `evidence`) | **`0.0`** | `33 / 590` | `14 / 15` | n/a | n/a | n/a | n/a | n/a | `39.6 / 30.2` |
| `decoupled_naive` (min-mask + nominal-only convex LP) | **`0.0`** | `39 / 590` | `14 / 15` | n/a | n/a | n/a | n/a | n/a | `75.2 / 64.0` |
| **`strong_competent`** (exact `assess`, `K`/`K+1` multi-mask, 3-setup LP + 3-round mean-init IRLS) | **`0.0`** | `550 / 590` | **`13 / 15`** | **`0.2972`** (FAIL) | **`0.3011`** (FAIL) | **`0.2866`** (FAIL) | `1.1180` | **`0.6178`** (FAIL) | `89.4 / 121.9` |
| `min_mask_only` (exact `assess` + non-convex DC sparing, `\|f\|=K` only) | **`0.0`** | `589 / 590` | `1 / 15` | `0.1115` | `0.1138` | `0.1059` | `1.0593` | **`0.6204`** (FAIL) | `37.3 / 56.6` |
| `independent_oracle` (Role B contract-only joint `K`/`K+1` + non-convex DC reference) | **`1.0`** | **`590 / 590`** | **`0 / 15`** | `0.1205` (`24.21%` hr) | `0.1231` (`24.00%` hr) | `0.1146` (`24.12%` hr) | `1.1337` (`17.73%` hr) | `0.4839` (`16.58%` hr) | `107.6 / 114.2` |

*Discrimination summary:* `strong_competent` passes 100% of integrity, boundary, probability, and per-case safety checks, yet fails **4 of 5 pooled axes** (`ipsilateral_salivary`, `contralateral_salivary`, `swallowing`, `residual`) and **13 of 15 families** (all 12 regimes fail all 3 organ sparing limits). `min_mask_only` proves that ignoring the coupled mask-expansion (`K+1`) trade-off fails pooled `residual` (`0.6204 > 0.580`).

---

## 4. Native Harbor 0.28.0 Double Baseline Results

- **Harbor `oracle`**: **`reward = 1.0`**, `0` exceptions, **`590 / 590` pass (`0` fail)**, verifier wall `121.314s` (`cpu_sec = 97.076s`, `avg_cores = 0.800`, `peak_rss = 86.52 MiB`, total job runtime `2m 35s`). Timeout ratio: `600.0 / 121.314 = 4.95×` (`>= 4×` required; `6.18×` vs CPU time).
- **Harbor `nop`**: **`reward = 0.0`**, `0` exceptions, **`25 / 590` pass (`565` fail)**, verifier wall `22.619s` (`peak_rss = 36.97 MiB`, total job runtime `45s`).

### Harbor `oracle` Per-Regime & Pooled SLA Headroom Table

| Regime / Summary | Ipsi Sal | Contra Sal | Swallowing | Bath | Residual |
|---|---:|---:|---:|---:|---:|
| `regime_01_lateralized_standard` | `0.1198` | `0.1221` | `0.1138` | `1.0932` | `0.3496` |
| `regime_02_midline_bilateral_coupled` | `0.1261` | `0.1283` | `0.1200` | `1.1339` | `0.5299` |
| `regime_03_missing_modality_sparse` | `0.1324` | `0.1349` | `0.1261` | `1.1532` | `0.4971` |
| `regime_04_discordant_false_positive` | `0.1293` | `0.1312` | `0.1229` | `1.0942` | `0.3525` |
| `regime_05_heavy_tail_posterior` | `0.1243` | `0.1264` | `0.1177` | `1.1173` | `0.5084` |
| `regime_06_tight_cord_constraint` | `0.1266` | `0.1296` | `0.1204` | `1.1638` | `0.4407` |
| `regime_07_high_setup_sensitivity` | `0.1288` | `0.1321` | `0.1228` | `1.1664` | `0.5337` |
| `regime_08_strong_cross_dose_sharing` | `0.1259` | `0.1278` | `0.1198` | `1.1231` | `0.4282` |
| `regime_09_bimodal_parotid_trap` | `0.1204` | `0.1231` | `0.1148` | `1.0890` | `0.4932` |
| `regime_10_swallowing_constrictor` | `0.1313` | `0.1343` | `0.1247` | `1.1611` | `0.5130` |
| `regime_11_high_scatter_dense_bath` | `0.1256` | `0.1283` | `0.1190` | `1.1359` | `0.5447` |
| `regime_12_multistress_large_library` | `0.1250` | `0.1284` | `0.1185` | `1.1111` | `0.4831` |
| **Max across 12 regimes** | **`0.1324`** | **`0.1349`** | **`0.1261`** | **`1.1664`** | **`0.5447`** |
| **Regime Limit** | `0.194` | `0.187` | `0.178` | `1.440` | `0.741` |
| **Max-Regime Headroom** | **`31.74%`** | **`27.87%`** | **`29.14%`** | **`19.00%`** | **`26.49%`** |
| **Pooled Mean (12 regimes)** | **`0.1263`** | **`0.1289`** | **`0.1200`** | **`1.1285`** | **`0.4728`** |
| **Pooled Limit** | `0.159` | `0.162` | `0.151` | `1.378` | `0.580` |
| **Pooled Headroom** | **`20.57%`** | **`20.45%`** | **`20.51%`** | **`18.10%`** | **`18.47%`** |

All 3 prior Role A defects (`field == 0` empty-mask crash, cord/setup-blind beam search on dense libraries, and hardcoded min-size mask selection) are cleanly resolved in `solution/planning.py`. Every pooled SLA sits squarely in the `18.1%–20.6%` headroom sweet spot. Task is ready for Role C.
