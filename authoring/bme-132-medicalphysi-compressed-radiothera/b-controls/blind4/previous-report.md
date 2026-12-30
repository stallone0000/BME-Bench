# Round 3 independent verification

**Return to Role A.** Native Harbor 0.28.0 scored the supplied oracle 0.0. All physical checks and all six pooled ceilings passed. Three courses missed individual ceilings. The pooled Sensitivity margin was also below 15%.

## Scope and independence

The public SHA-256 manifest matched all nine files. No identifying leaks or material contract ambiguity surfaced. The Apache links are standard license references. The authorized ARM64 physics image inherits root. I checked the upstream strict split, seeded randomized SVD and lifted dose constraint against the local source after the blind freeze. These are synthetic CPU photon courses with a real numerical engine.

I set the previous tests aside unread and wrote the full verifier before opening the solution. The original blind freeze and Harbor pilot are preserved in b-controls/blind3 as pilot.sha256, pilot.py and pilot.json. That generator could omit peripheral primary rays and used a fixed percentage split that put primary coefficients into the residual. After reviewing the pilot and prior generator I adopted four nearest rays per projection and a threshold above the scatter tail. The final generator revision therefore followed oracle access. The new scorer, worker protocol and limits stayed fixed. The final manifest is freeze. All reported release runs use this revision.

## Hidden suite

Seed 831047 + i generates case i. The two cases per family differ in field orientation, compression rank, course length and anatomy. Each family contributes one sixth to the pooled mean. Every course also faces each individual maximum. Projected rays, dense low-rank scatter, unresolved noise, heterogeneous volumes and rotating row restrictions are regenerated per case.

| IDs | Regime | Field grid | Fractions | Stress |
|---|---|---|---|---|
| 0–1 | drift | 3×5×6 | 4–5 | lateral drift through zero |
| 2–3 | reversal | 4×5×5 | 5–6 | alternating signed shifts |
| 4–5 | output_loss | 5×4×6 | 6–7 | 0.82 opening gain with restricted sweeps |
| 6–7 | edge_shift | 4×6×6 | 4–5 | persistent offset, 4 Gy nominal fraction |
| 8–9 | late_squeeze | 4×5×7 | 5–6 | terminal window at most 0.64 and gain 0.94 |
| 10–11 | alternating | 5×5×6 | 7–8 | opposing field gains and staggered restrictions |

The parent snapshots regular Python sources, verifies both prefixes and the empty initializer, runs the trusted split and preserves CSR structure. Separate unprivileged workers return shape-checked float64 buffers. Only the three model arrays cross from calibration to planning. Each new planner sees the current transfer and prior ledgers. The parent assigns registered intensity and its latent product to the trusted lifted expression and computes dense dose independently. Checks include exact command bounds, row opening cost, both dose paths, fractional-volume biological tails, count coverage, field-separated delivery errors and directional smoothness. The watchdog samples visible RSS every 100 ms, enforces 3 GiB and sends TERM/KILL at 548/550 seconds. Worker shutdown has a 15-second deadline. No extra syscall filters are installed. Isolation relies on the contractual ban on side channels and background processes. Manual Docker runs disabled networking. The public TOML omits an explicit network setting. No verifier step needs network access.

## Native Harbor receipts

| Agent | Reward | Local pass / fail | Exceptions | Harbor verifier s | Internal s | Peak RSS bytes |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 0.0 | 9 / 3 | 0 | 29.191160 | 28.192175 | 350257152 |
| nop | 0.0 | 0 / 12 | 0 | 6.173642 | 4.663845 | 284643328 |

The 600-second timeout exceeds four times the measured oracle verification time of 29.191160 seconds. Counts describe local checks. The binary reward also requires all pooled limits and normal completion.

## Discrimination

| Submission | Pass | Fail | Reward | Decisive finding |
|---|---:|---:|---:|---|
| Native nop | 0 | 12 | 0.0 | zero command and missing Delivery denominator |
| Standalone least squares | 0 | 12 | 0.0 | compiles but removes the optimization prefix, rejected before dispatch |
| Static 0.70 nominal command | 0 | 12 | 0.0 | sweep and compression errors |
| Strong competent baseline | 1 | 11 | 0.0 | pooled Sensitivity and Delivery, local misses in all six families |
| Reconstructed Round 2 oracle | 4 | 8 | 0.0 | pooled Sensitivity and eight local misses |
| Planner exception | 0 | 12 | 0.0 | worker error |
| NaN | 0 | 12 | 0.0 | nonfinite |
| Wrong shape | 0 | 12 | 0.0 | row matrix instead of vector |

The independent prior B controls were replayed from private copies. The strong control combines masked completion, weighted L-BFGS refitting, a two-stage remaining-course CLARABEL controller, dose history, sweep limits and iterative biological safety cuts. It completed every course without physical violations. Round 2 had no passing native oracle on its final B suite. I reconstructed its strategy by reversing the documented probe2 changes to weights, iterations and regularization in the archived B copy.

## Quantitative comparison

Headroom is 100 × (1 − oracle / ceiling). Values below display 12 significant digits. Full float values are in the JSON receipts.

| Measurement | Ceiling | Oracle | Strong | Round 2 | Oracle headroom |
|---|---:|---:|---:|---:|---:|
| Kernel mean | 0.0151 | 0.0119187016325 | 0.00862916724282 | 0.0096178945028 | 21.068% |
| Kernel max | 0.0182 | 0.0132613111674 | 0.00982635850928 | 0.0108350318932 | 27.136% |
| Fields mean | 0.00223 | 0.00171261155202 | 0.0014246455196 | 0.0019113151721 | 23.201% |
| Fields max | 0.00246 | 0.0019257948073 | 0.00171416549109 | 0.00222832832874 | 21.716% |
| Sensitivity mean | 0.000755 | 0.000728075379921 | 0.00109319802424 | 0.000967235885981 | 3.566% |
| Sensitivity max | 0.000915 | 0.000938200970909 | 0.00128943288471 | 0.00111352430572 | -2.536% |
| Delivery mean | 0.00089 | 0.000641342361289 | 0.00125091554253 | 0.000467747575972 | 27.939% |
| Delivery max | 0.00111 | 0.000776284710159 | 0.00154066165347 | 0.000577281874523 | 30.064% |
| Target mean | 0.0159 | 0.0117817555338 | 0.00421759444451 | 0.00218992525357 | 25.901% |
| Target max | 0.0181 | 0.0202672569423 | 0.0119435599151 | 0.00484742247163 | -11.974% |
| Burden mean | 0.548 | 0.447067222444 | 0.454906554972 | 0.458289301577 | 18.418% |
| Burden max | 0.555 | 0.452550113065 | 0.459090315095 | 0.461415915364 | 18.459% |

## Reproduction and repair evidence

Case 6 at seed 831053 has Sensitivity 0.0009382009709091019 against 0.000915. Cases 8 and 9 at seeds 831055 and 831056 have Target 0.020267256942319067 and 0.018988503384348192 against 0.0181. Their terminal mean normalized target doses were 0.8394418030475042 and 0.848177612583056. The known final sweep restrictions coincide with unobserved output loss. An independent replay using the previous scorer matched all six metrics on each failing case within 1e-12 and verified field conservation, support and gain limits on every transfer.

For 15% headroom the pooled Sensitivity must reach 0.00064175 or lower, worst Sensitivity 0.00077775 or lower and worst Target 0.015385 or lower. A private feasibility probe raised the adjoint weight from 950 to 2600, allowed 600 initial iterations and used 0.955 nominal future output. It scored 1.0 with 12/12 locally. It still missed release margins on Kernel mean (0.01385417548679787), Fields maximum (0.0020948513763786414), Sensitivity mean and maximum (0.0006457013211394073 and 0.0008774867324098941), and Target maximum (0.015798768229012147). Rebalance the calibration objectives and reserve for low terminal output together. The public oracle was left unchanged.

From the repository root the following replays the frozen suite and controls. Native replay replaces the named job directories. The receipts and scripts are private under b-controls/blind3.

```bash
id=bme-132-medicalphysi-compressed-radiothera
d=$PWD/authoring/$id/b-controls/blind3
(cd tasks/$id/tests && sha256sum -c "$d/freeze")
bash "$d/native.sh"
docker build -t bmebench-b-$id:verify tasks/$id/environment
for name in strong archived static standalone-bypass crash nan shape probe; do
  bash "$d/manual.sh" "$name"
done
python3 "$d/metrics.py"
bash "$d/check.sh"
docker rmi -f bmebench-b-$id:verify || true
```
