# Round 2 independent verification

**Ready for Role C.** The oracle passed all 106 checks. Its smallest numerical margin was 17.4545% on R07 Censored. The independent strong control failed 57 limits, with at least three failures in each regime. All four required controls scored zero.

## Blind review and execution

The nine public file hashes match the handoff. The public text and file names contain no identifying paper references, URLs, local account or host names, or private paths. The image inherits root from bmebench-base-neuro-signal:arm64. This CPU task uses no GPU or external data. The phantom extends the supplied functional connectivity code. After freezing the independent implementation, I compared the two locked expert forward methods to the local upstream Network/FC_SC_gen/models sources by Python AST. Both matched.

I moved the prior tests unopened to the private preblind directory before writing the new suite. The first implementation was frozen before opening solution files. A static run exposed a replay indexing error that counted a 25th scan. I separated the replay counter from its seed index and added partial result checkpoints for interrupted runs. Draws, metrics and ceilings stayed fixed. Both native jobs and the controls were rerun after the correction. The final manifest is b-controls/freeze.sha256. Earlier jobs are preserved outside the active job paths.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Exceptions | Harbor verification seconds | Sampled peak bytes |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 106 | 0 | 0 | 30.094493 | 994238464 |
| nop | 0.0 | 2 | 1 | 0 | 3.949629 | 754749440 |

The 600 s outer timeout gives 19.94× the measured oracle verifier interval. The inner budget is 570 s. The monitor samples anonymous plus shared cgroup memory every 0.2 s with summed RSS fallback and fails above 3,221,225,472 bytes. The largest retained calibration discrepancy was 8.88178e-15 against a strict 1e-10 limit.

## Workload and checks

Each row in tests/design has two independent streams keyed by 0x791cde35, 0x5aca1439 and zero-based scan number. All draws are kept. Each scan has one subject and 24 independent repeats under the same ordered recruitment pairs. The state recurrences continue across all boundaries. Repeated sources contribute separately. The first and last frame outages alternate, with two interior outages, sample drops and six network gaps. The twelve profiles cover ordinary acquisition, seven-frame loss, increased noise, frequent spikes, long transit, persistent spin history, strong partial volume, nine-frame loss with noise, high motion AR, gaps with impulses, strong event memory and combined stress.

The scoring process hashes the two locked modules before and after evaluation, calibrates raw echoes through the expert banks and passes only the masked signal and scan to a persistent worker. The worker calls the wrapper, tracks extraction, both correlations and module refinement, and checks input bytes and output schema. Only fixed-size float64 arrays return to the scorer. Saved predictions are ignored. This checks the documented path within Harbor's shared main container. It does not provide a security boundary against malicious root code.

Every scan checks finiteness, amplitude, response projection, nonconstant columns, temporal Pearson agreement, matrix range, symmetry, unit diagonals and lower-triangle eigenvalues. Scan zero must reproduce all four arrays exactly after the other 23 scans. The 106 checks comprise 24 scan gates, three integration checks, 78 limits and one resource check. Early failures report only checks reached. The contract defines valid scanner inputs only. Malformed outputs are tested with private controls. The independent audit reproduces calibration and six reductions on all 24 scans, tests zero error at truth and rejects eight invariant violations.

## Docker controls

The private Round 1 Role B implementations were reused unchanged for independent comparison. The standalone program writes an FC archive outside the wrapper. Static projects zero-filled measurements onto the basis. Strong searches nine delays, alternates robust weighted parcel fits and packet history estimation for twelve iterations, projects delay gradients, whitens event innovations and matches ordered covariance pairs. It propagates carry into cohort windows and shrinks subject FC. Its pooled cohort estimate passes. The other five pooled axes fail.

| Control | Reward | Pass | Fail | Total reached | Seconds | Peak bytes | Evidence |
|---|---:|---:|---:|---:|---:|---:|---|
| Nop | 0.0 | 2 | 1 | 3 | 4.021 | 754208768 | Legacy mask call |
| Standalone bypass | 0.0 | 2 | 1 | 3 | 4.434 | 754262016 | Archive ignored, legacy mask call |
| Static | 0.0 | 28 | 78 | 106 | 13.711 | 805605376 | Decoupled projection, 78 missed limits |
| Strong competent baseline | 0.0 | 49 | 57 | 106 | 49.108 | 924684288 | Alternating solver, 57 missed limits |
| Round 1 frozen oracle | 0.0 | 97 | 9 | 106 | 45.219 | 1001545728 | Matches r1-freeze.sha256, 9 missed limits |
| Archived Round 0 winner | 0.0 | 12 | 2 | 14 | 570.488 | 1893064704 | Verbatim recovered winner, timeout |
| Nonfinite | 0.0 | 2 | 1 | 3 | 4.044 | 756576256 | NaN cohort |
| Input mutation | 0.0 | 2 | 1 | 3 | 6.054 | 754216960 | Read-only signal |
| Stateful | 0.0 | 26 | 1 | 27 | 18.114 | 805421056 | Replay mismatch |
| Scanner edit | 0.0 | 1 | 1 | 2 | 0.409 | 16130048 | Hash mismatch |
| Memory | 0.0 | 0 | 2 | 2 | 6.371 | 3374800896 | Excess allocation |

The archive contains a Round 0 agent winner. Round 1 ended in repair, so the additional Round 1 check uses the exact frozen pre-repair oracle. The archived agent's first pair alone fails the following limits independently of runtime.

| R01 | Archived pair RMS | Ceiling |
|---|---:|---:|
| Retained | 0.3700203233 | 0.11449 |
| Censored | 0.5211357558 | 0.21340 |
| Run | 0.0633642864 | 0.02352 |
| Windows | 0.1459283712 | 0.05241 |
| Change | 0.0233667928 | 0.00733 |
| Cohort | 0.0810465571 | 0.07534 |

## Numerical evidence

Margin is 100 × (1 − oracle RMS / ceiling). Comparisons use full precision. The pooled Change margin exceeds the preferred 24% upper target. Five other pooled margins are within the preferred range. Individual guards vary with the two fresh draws. No limits were retuned.

| Family | Axis | Oracle RMS | Strong RMS | Round 1 RMS | Ceiling | Margin % |
|---|---|---:|---:|---:|---:|---:|
| Pooled | Retained | 0.0976368007 | 0.1583605469 | 0.1197406542 | 0.12276 | 20.4653 |
| Pooled | Censored | 0.1753139318 | 0.2803314019 | 0.2408873936 | 0.22511 | 22.1208 |
| Pooled | Run | 0.0202049920 | 0.0339557046 | 0.0253250125 | 0.02554 | 20.8888 |
| Pooled | Windows | 0.0454288130 | 0.0765974313 | 0.0547162112 | 0.05758 | 21.1031 |
| Pooled | Change | 0.0052855637 | 0.0092631153 | 0.0066258505 | 0.00714 | 25.9725 |
| Pooled | Cohort | 0.0588695406 | 0.0582966259 | 0.0588695406 | 0.07459 | 21.0758 |
| R01 | Retained | 0.0874233241 | 0.1193746570 | 0.0961752228 | 0.11449 | 23.6411 |
| R01 | Censored | 0.1475957121 | 0.2278229353 | 0.2350131023 | 0.21340 | 30.8361 |
| R01 | Run | 0.0170510033 | 0.0248958232 | 0.0215835887 | 0.02352 | 27.5042 |
| R01 | Windows | 0.0371076862 | 0.0552129843 | 0.0450515599 | 0.05241 | 29.1973 |
| R01 | Change | 0.0034098643 | 0.0070493170 | 0.0059285097 | 0.00733 | 53.4807 |
| R01 | Cohort | 0.0580540172 | 0.0578138317 | 0.0580540172 | 0.07534 | 22.9440 |
| R02 | Retained | 0.0936080960 | 0.1305388017 | 0.1102760021 | 0.12312 | 23.9700 |
| R02 | Censored | 0.1968566545 | 0.3178067132 | 0.2661728152 | 0.31222 | 36.9494 |
| R02 | Run | 0.0200610046 | 0.0307956366 | 0.0253136951 | 0.02885 | 30.4645 |
| R02 | Windows | 0.0449786738 | 0.0700319240 | 0.0554567176 | 0.06514 | 30.9508 |
| R02 | Change | 0.0051992799 | 0.0084767068 | 0.0072737471 | 0.01090 | 52.3002 |
| R02 | Cohort | 0.0585884553 | 0.0581868364 | 0.0585884553 | 0.07554 | 22.4405 |
| R03 | Retained | 0.1138020753 | 0.1667111873 | 0.1393337844 | 0.15130 | 24.7838 |
| R03 | Censored | 0.1977139805 | 0.2741428881 | 0.2714436563 | 0.27399 | 27.8390 |
| R03 | Run | 0.0232623653 | 0.0343005942 | 0.0292147373 | 0.03120 | 25.4411 |
| R03 | Windows | 0.0521833849 | 0.0776063654 | 0.0633561478 | 0.07002 | 25.4736 |
| R03 | Change | 0.0055968311 | 0.0080703101 | 0.0068026280 | 0.01041 | 46.2360 |
| R03 | Cohort | 0.0591514159 | 0.0578638153 | 0.0591514159 | 0.07554 | 21.6952 |
| R04 | Retained | 0.0970406763 | 0.1439747302 | 0.1433269130 | 0.13008 | 25.3992 |
| R04 | Censored | 0.1577334010 | 0.2273460230 | 0.2481933294 | 0.24842 | 36.5054 |
| R04 | Run | 0.0191498173 | 0.0287712236 | 0.0279487921 | 0.02663 | 28.0893 |
| R04 | Windows | 0.0448072958 | 0.0665382742 | 0.0594960788 | 0.06034 | 25.7420 |
| R04 | Change | 0.0051476723 | 0.0078930787 | 0.0072478328 | 0.00919 | 43.9862 |
| R04 | Cohort | 0.0580062707 | 0.0580062707 | 0.0580062707 | 0.07507 | 22.7304 |
| R05 | Retained | 0.0910658473 | 0.1286633501 | 0.1052599213 | 0.11942 | 23.7432 |
| R05 | Censored | 0.1461465970 | 0.2111300749 | 0.1643288136 | 0.21218 | 31.1214 |
| R05 | Run | 0.0183193545 | 0.0267025457 | 0.0207660446 | 0.02378 | 22.9632 |
| R05 | Windows | 0.0413964596 | 0.0598573745 | 0.0454883316 | 0.05307 | 21.9965 |
| R05 | Change | 0.0053517644 | 0.0071309388 | 0.0059190843 | 0.00741 | 27.7765 |
| R05 | Cohort | 0.0576763132 | 0.0576763132 | 0.0576763132 | 0.07495 | 23.0469 |
| R06 | Retained | 0.0854273095 | 0.1649932545 | 0.0969656604 | 0.11670 | 26.7975 |
| R06 | Censored | 0.1228956879 | 0.2360018794 | 0.1769928090 | 0.19016 | 35.3725 |
| R06 | Run | 0.0167488639 | 0.0338613670 | 0.0195231066 | 0.02337 | 28.3318 |
| R06 | Windows | 0.0372575285 | 0.0768981593 | 0.0432776882 | 0.05193 | 28.2543 |
| R06 | Change | 0.0037251061 | 0.0088350867 | 0.0042780988 | 0.00709 | 47.4597 |
| R06 | Cohort | 0.0600427485 | 0.0589226878 | 0.0600427485 | 0.07571 | 20.6938 |
| R07 | Retained | 0.0913721197 | 0.1464445068 | 0.1038385210 | 0.12567 | 27.2920 |
| R07 | Censored | 0.1592385778 | 0.2268877636 | 0.1968775566 | 0.19291 | 17.4545 |
| R07 | Run | 0.0184796779 | 0.0299633706 | 0.0218238206 | 0.02425 | 23.7951 |
| R07 | Windows | 0.0408407736 | 0.0676548006 | 0.0480118871 | 0.05394 | 24.2848 |
| R07 | Change | 0.0048181333 | 0.0083102046 | 0.0057179860 | 0.00707 | 31.8510 |
| R07 | Cohort | 0.0604647063 | 0.0584698935 | 0.0604647063 | 0.07549 | 19.9037 |
| R08 | Retained | 0.1127793470 | 0.1742971743 | 0.1267003285 | 0.14323 | 21.2600 |
| R08 | Censored | 0.2530433146 | 0.4144878985 | 0.2777007922 | 0.39632 | 36.1518 |
| R08 | Run | 0.0255496812 | 0.0419353188 | 0.0286516567 | 0.03565 | 28.3319 |
| R08 | Windows | 0.0585377142 | 0.0968274451 | 0.0644714239 | 0.08080 | 27.5523 |
| R08 | Change | 0.0076207680 | 0.0141760092 | 0.0084229907 | 0.01416 | 46.1810 |
| R08 | Cohort | 0.0584868395 | 0.0581167491 | 0.0584868395 | 0.07529 | 22.3179 |
| R09 | Retained | 0.0904454890 | 0.2093383174 | 0.1050368445 | 0.12111 | 25.3196 |
| R09 | Censored | 0.1263453823 | 0.2624288642 | 0.2040700259 | 0.18826 | 32.8878 |
| R09 | Run | 0.0167176883 | 0.0423035807 | 0.0214472826 | 0.02337 | 28.4652 |
| R09 | Windows | 0.0381314073 | 0.0941902340 | 0.0467054847 | 0.05247 | 27.3272 |
| R09 | Change | 0.0040026758 | 0.0101895820 | 0.0061968804 | 0.00719 | 44.3300 |
| R09 | Cohort | 0.0584765402 | 0.0581259349 | 0.0584765402 | 0.07451 | 21.5185 |
| R10 | Retained | 0.0961964038 | 0.1384019872 | 0.1174147689 | 0.12528 | 23.2149 |
| R10 | Censored | 0.2233682363 | 0.3462884614 | 0.2626180761 | 0.30422 | 26.5767 |
| R10 | Run | 0.0232039908 | 0.0344210371 | 0.0270283678 | 0.02907 | 20.1789 |
| R10 | Windows | 0.0501859277 | 0.0759245366 | 0.0577893710 | 0.06593 | 23.8800 |
| R10 | Change | 0.0063161252 | 0.0097063272 | 0.0072952077 | 0.00991 | 36.2651 |
| R10 | Cohort | 0.0583832293 | 0.0583832293 | 0.0583832293 | 0.07538 | 22.5481 |
| R11 | Retained | 0.0899026148 | 0.1541426260 | 0.1122126246 | 0.11600 | 22.4977 |
| R11 | Censored | 0.1500729775 | 0.2295888957 | 0.2424328006 | 0.22030 | 31.8779 |
| R11 | Run | 0.0190483615 | 0.0331726945 | 0.0246638259 | 0.02511 | 24.1403 |
| R11 | Windows | 0.0418367566 | 0.0734308207 | 0.0506308109 | 0.05572 | 24.9161 |
| R11 | Change | 0.0047666050 | 0.0076175372 | 0.0055926689 | 0.00760 | 37.2815 |
| R11 | Cohort | 0.0598104001 | 0.0592913464 | 0.0598104001 | 0.07632 | 21.6321 |
| R12 | Retained | 0.1159601050 | 0.1969380682 | 0.1611175716 | 0.15923 | 27.1745 |
| R12 | Censored | 0.1734461614 | 0.3134272891 | 0.3022659687 | 0.28271 | 38.6487 |
| R12 | Run | 0.0225102733 | 0.0408970669 | 0.0323512748 | 0.03242 | 30.5667 |
| R12 | Windows | 0.0521065727 | 0.0923340926 | 0.0691313578 | 0.07285 | 28.4742 |
| R12 | Change | 0.0060265902 | 0.0112111828 | 0.0077512661 | 0.01067 | 43.5184 |
| R12 | Cohort | 0.0592216953 | 0.0586809063 | 0.0592216953 | 0.07526 | 21.3105 |

## Reproduction

From the repository root, run the following commands. Native job records are under synth/b-verify-jobs. Private logs and scripts are under b-controls/r2. The scorer uses the frozen row and limit files for every run.

```bash
id=bme-117-npjdigitalme-braincsd-a-hierarchic
b=authoring/$id/b-controls/r2
sha256sum -c authoring/$id/b-controls/freeze.sha256
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/run.sh" nop standalone-bypass static strong round1 archived nonfinite mutation replay tamper memory
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/$b:/control:ro" bmebench-b-$id:verify python3 /control/audit.py
bash "$b/native.sh" oracle nop
docker rmi -f bmebench-b-$id:verify || true
```
