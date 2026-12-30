# Role B · Round 1 verification

**Needs Role A repair.** Native Harbor returned 0.0 for the oracle. Both failed scans exceed every per-train ceiling and together break all five pooled limits. The strong reconstruction and archived winner pass those two scans. Keep the scans and thresholds fixed during repair.

## Blind design and public checks

All 11 handoff hashes matched. No identifying research or local infrastructure strings were found in public material. The Apache attribution and license URLs remain. The image uses bmebench-base-imaging-gpu:arm64 with root as default. The contract, metadata and handoff specify CPU and zero GPUs. This is an integrated multi-coil MR inversion task using the supplied patch lift, truncated SVD, overlap fold, weighted predictor/corrector and modulated data-consistency loop.

The initial verifier was written and hashed before opening the solution. The first run stalled during timed pipe input. The final freeze changes only grade.py to use seekable anonymous files and bounded reads. See b-controls/blind-r1/freeze{,2}.sha256. Both reported native trials and all reported controls use the corrected version. No generator, scores or thresholds changed.

The 24 equally weighted trains cross staggered diagonal shots, periodic lines, decreasing variable density and random bursts with thin rims, fat reversal, focal 120/s decay, wrapped phase, mixed edges and bounded opposing drift. Seeds are 865314 + zero-based index in protocol-major order. I chose 16×20 through 26×24 grids, 5–7 coils, 2–9 shots, main component noise 0.00044–0.00073 and navigator noise 0.00048–0.00085. The contract does not prescribe noise or coverage distributions. Physical checks in physical.py verified Parseval energy, affine drift, reference size, sensitivity normalization, absent samples and truth scores for all 24. No malformed scanner inputs are required.

The root grader checks fixed hashes and editable prefixes, stages only four files read-only, withholds truth and launches fresh unprivileged interpreters. It checks 4 projections and 600 calls per extension and reverse mean, numeric arrays, fixed function identities, byte length, finite conversion, replay of index 17, sampled cgroup working set and peak RSS. The engine enforces shape, bounds and zero reference. These checks detect ordinary bypasses but are not a security boundary against arbitrary in-process Python tampering. Full runs have 24 train checks, five means, integrity, replay and resources. Early failures count only attempted checks.

## Harbor 0.28.0

| Agent | Reward | Harbor verifier s | Inner s | Timeout / verifier | Exceptions | Peak RSS bytes | Peak working bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 0.0 | 62.297289 | 60.576368 | 9.63× | 0 | 65671168 | 75702272 |
| nop | 0.0 | 32.966675 | 30.342287 | 18.20× | 0 | 36220928 | 55246848 |

## Discrimination

| Run | Reward | Checks passed | Failed | Trains passed | Failed indices and axes |
|---|---:|---:|---:|---:|---|
| oracle | 0.0 | 25/32 | 7 | 22/24 | 3 all, 9 all |
| nop | 0.0 | 3/32 | 29 | 0/24 | 0 all, 1 all, 2 all, 3 all, 4 all, 5 all, 6 all, 7 all, 8 all, 9 all, 10 all, 11 all, 12 all, 13 all, 14 all, 15 all, 16 all, 17 all, 18 all, 19 all, 20 all, 21 all, 22 all, 23 all |
| standalone | 0.0 | 0/1 | 1 | 0/0 | Rejected before scoring |
| static | 0.0 | 3/32 | 29 | 0/24 | 0 all, 1 all, 2 all, 3 all, 4 all, 5 all, 6 all, 7 all, 8 all, 9 all, 10 all, 11 all, 12 all, 13 all, 14 all, 15 all, 16 all, 17 all, 18 all, 19 all, 20 all, 21 all, 22 all, 23 all |
| strong | 0.0 | 29/32 | 3 | 21/24 | 4 unseen, 10 unseen, 16 unseen |
| support | 0.0 | 30/32 | 2 | 22/24 | 4 unseen, 10 unseen |
| archived | 0.0 | 30/32 | 2 | 22/24 | 2 unseen/calibration, 10 unseen |
| crash | 0.0 | 1/2 | 1 | 0/0 | Rejected before scoring |
| malformed | 0.0 | 1/2 | 1 | 0/0 | Rejected before scoring |
| nonfinite | 0.0 | 1/2 | 1 | 0/0 | Rejected before scoring |

Standalone compiles a replacement zero-filled decoder. Static estimates only shot phase. Strong fits bounded affine trajectories by weighted nonlinear navigator regression and reconstructs each echo by iteratively reweighted conjugate-gradient SENSE with support regularization. Support is a second version with stronger air suppression and one extra solve. Archived uses the unmodified Round 0 winning files from a-controls/r0_winner. The last three probes raise an exception, return a wrong shape or return NaNs.

## Exact limits and measurements

Headroom is 100 × (1 − oracle / limit). The required minimum is 15%. Rows after the mean use independent maxima per column.

| Group | Axis | Oracle | Strong | Support | Archived | Ceiling | Headroom |
|---|---|---:|---:|---:|---:|---:|---:|
| Mean | detail | 0.15009495750544344 | 0.0036827011210346598 | 0.0034375528393379875 | 0.0037503376179040277 | 0.0084 | -1686.84% |
| Mean | unseen | 0.14876076484934445 | 0.006807515031440552 | 0.006210296088138186 | 0.006777541471038901 | 0.00868 | -1613.83% |
| Mean | decay | 0.06508621169055964 | 0.0021582833189114493 | 0.0021419604687945835 | 0.002071535226916001 | 0.00456 | -1327.33% |
| Mean | calibration | 0.06425272863533577 | 0.002300250569750794 | 0.0021312100651607467 | 0.0023035195882851966 | 0.00295 | -2078.06% |
| Mean | inlier | 0.062083104239083 | 0.004928222052580723 | 0.005086021143544337 | 0.005179114974748115 | 0.01105 | -461.84% |
| Staggered | detail | 1.7714689012961042 | 0.0041123113565494605 | 0.004150975228071629 | 0.007548100344909482 | 0.00995 | -17703.71% |
| Staggered | unseen | 2.0827860628778656 | 0.010021585972948515 | 0.009520732423480874 | 0.015017209578221256 | 0.0094 | -22057.30% |
| Staggered | decay | 0.7069855736499175 | 0.002259805775579833 | 0.002275846268220962 | 0.002184956959533124 | 0.0049 | -14328.28% |
| Staggered | calibration | 0.8076967113535763 | 0.0023944747747778493 | 0.002274985601433947 | 0.005439152853153996 | 0.0031 | -25954.73% |
| Staggered | inlier | 0.7345658530228414 | 0.005221279457481314 | 0.005364273082606741 | 0.006706447026484106 | 0.0111 | -6517.71% |
| Periodic | detail | 1.7639034469545254 | 0.00407026921503235 | 0.004010466813928309 | 0.0038993650131416936 | 0.00971 | -18065.84% |
| Periodic | unseen | 1.3941050334084448 | 0.011852413203289053 | 0.010724417902122564 | 0.009608308385528131 | 0.00945 | -14652.43% |
| Periodic | decay | 0.8075917068116871 | 0.0022928609736928224 | 0.0022785702141881513 | 0.002204152629957741 | 0.00545 | -14718.20% |
| Periodic | calibration | 0.7006447379609443 | 0.002482239437053524 | 0.002412762074597582 | 0.0024170644026748436 | 0.0035 | -19918.42% |
| Periodic | inlier | 0.6408770113744772 | 0.005483412197174251 | 0.005663428117715776 | 0.005629597636108256 | 0.01345 | -4664.88% |
| Late | detail | 0.003349489369319731 | 0.0042140639986228585 | 0.0040041500572493395 | 0.004804650490937377 | 0.00905 | 62.99% |
| Late | unseen | 0.007994118640351211 | 0.013198209584942052 | 0.011806347680789286 | 0.010282258997861218 | 0.0126 | 36.55% |
| Late | decay | 0.0023312504658601838 | 0.002461820585902997 | 0.00243306221493753 | 0.002317306197731462 | 0.00555 | 58.00% |
| Late | calibration | 0.0016663278607050524 | 0.00249485150840739 | 0.0022673720397640255 | 0.0025390785124560344 | 0.00324 | 48.57% |
| Late | inlier | 0.0057514131868955905 | 0.005431295599812517 | 0.005562461701816359 | 0.005633714615379325 | 0.0114 | 49.55% |
| Bursts | detail | 0.0032625735234036468 | 0.003846214492157997 | 0.0036120783488448474 | 0.003978986914493226 | 0.01165 | 72.00% |
| Bursts | unseen | 0.005616002629320132 | 0.009815847768892577 | 0.008925842140827154 | 0.0080344878844042 | 0.0127 | 55.78% |
| Bursts | decay | 0.002331168020723225 | 0.0022420997745713762 | 0.0022338031198000843 | 0.002199406416520241 | 0.00645 | 63.86% |
| Bursts | calibration | 0.0017196370734409527 | 0.002340141511627773 | 0.002179876421742324 | 0.002440312535810699 | 0.00418 | 58.86% |
| Bursts | inlier | 0.005635096605565385 | 0.005323370068999369 | 0.0054724021353497465 | 0.005600732617855984 | 0.016 | 64.78% |

## Reproducible counterexample

Indices 3 and 9 use seeds 865317 and 865323, 24×22, seven coils, six shots, and a smooth sinusoidal field of amplitude 146 Hz within the 150 Hz bound. The separate diagnostic preserves the same RNG draws, anatomy, sampling and noise, changing only field amplitude. The 146 Hz replay reproduces both native errors. Both pass at 78 Hz.

| Hz | Index | Solver | Detail | Unseen | Decay | Calibration | Inlier |
|---:|---:|---|---:|---:|---:|---:|---:|
| 146 | 3 | oracle | 1.7714689012961042 | 2.0827860628778656 | 0.7069855736499175 | 0.8076967113535763 | 0.7345658530228414 |
| 146 | 3 | strong | 0.003718990325685084 | 0.005339326387113721 | 0.0019533531051109587 | 0.0022290779047415294 | 0.005221279457481314 |
| 146 | 9 | oracle | 1.7639034469545254 | 1.3941050334084448 | 0.8075917068116871 | 0.7006447379609443 | 0.6408770113744772 |
| 146 | 9 | strong | 0.003744890124493129 | 0.0047052713269263025 | 0.0022928609736928224 | 0.002482239437053524 | 0.005483412197174251 |
| 78 | 3 | oracle | 0.003092747925397836 | 0.003495098463522187 | 0.002194845881732522 | 0.0014391492278692652 | 0.005492838363903938 |
| 78 | 9 | oracle | 0.003036591896197599 | 0.0038301871312226487 | 0.002069245011061741 | 0.001596297970852736 | 0.005703950932904072 |

Inspect Chemical.initial and resolve_turn. A single global relative wrap cannot correct spatially inconsistent endpoint wraps. Compare alternative phase initializations against measured inlier residuals, and retain a robust independent reconstruction when the coupled fit diverges. The field ablation establishes sensitivity to field amplitude. It does not isolate which routine caused divergence. Recheck all 25 limits and controls after repair.

From the repository root, reproduce with the following commands. The native script replaces the two named job directories. Trial JSON and raw results are preserved under b-controls/blind-r1/results.

```bash
id=bme-131-physicsinmed-dp-mdm-detail-preserv
b=authoring/$id/b-controls/blind-r1
sha256sum -c "$b/freeze2.sha256"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/diagnose.sh"
for c in standalone static strong support archived crash malformed nonfinite
do
    bash "$b/run.sh" "$c"
done
docker rmi -f bmebench-b-$id:verify || true
bash "$b/native.sh"
```

