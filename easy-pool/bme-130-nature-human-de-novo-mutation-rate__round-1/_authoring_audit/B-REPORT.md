# Independent Round 1 verification

**Ready for C.** Native Harbor 0.28.0 ran the oracle and untouched starter in separate Docker trials. Both finished with valid rewards and zero Harbor exceptions. The oracle verifier took 26.365766 s and nop took 0.898994 s. The outer 600 s timeout is 22.76 times the oracle duration. The internal budget is 580 s. Oracle worker peak was 174004 KiB against 524288 KiB. This is a two-CPU, zero-GPU task.

## Independence and workload

All nine public digests matched. Inspection found no prohibited identifiers or private paths. The ARM64 compbio base inherits root. The installed pedigree subset, transition, marker conversion and diploid assignment routines participate in chromosome inference. The public interface specifies synthetic offline data, with no clinical interpretation. No blocking ambiguity was found.

I moved the previous tests aside unread and wrote the generator, scorer, worker and harness from the public contract before inspecting the solution. The first freeze exceeded the prediction file limit. Subsequent pilots reduced child-rows and calibrated covariates under the published law. No public files or thresholds changed. All reported trials use the final freeze in b-controls/final.sha256.

Each cohort has 180 chromosomes. Even and odd indices select two stresses of 90 each. Assembly varies reversal bursts and shared phase endpoints. Gaps varies marker deserts and low-depth runs. Stutter varies common primary offsets and dropout. Overlap varies competing parental alleles and missing transmission links. Independent NumPy seeds use [731914, cohort index, chromosome index]. Sizes include 2 and 144 rows and 2 to 5 siblings. The 229890 child-rows generate 31265040 prediction bytes under the 32 MiB cap.

Each panel requires valid outputs. The 25 loss gates aggregate by their published denominators, including separate chromosome, child and motif-band rate groups. Each scope must pass every gate. No extra family thresholds apply. A failed worker or integrity check leaves unverified cases failed. The parent keeps latent labels separate, stages three regular files with protected hashes, and reads fixed-size binary predictions. The unprivileged worker checks installed operator code and calls on each panel. These checks establish execution, but cannot prove every intermediate value influenced the result. The parent also checks output constraints, samples memory and checks final resource usage. The shell cleans temporary files on exit.

## Control matrix

| Run | Pass | Fail | Reward |
|---|---:|---:|---:|
| oracle | 745 | 0 | 1.0 |
| nop | 0 | 745 | 0.0 |
| bypass | 0 | 745 | 0.0 |
| static | 720 | 25 | 0.0 |
| strong | 727 | 18 | 0.0 |
| winner | 724 | 21 | 0.0 |

Nop reached the unimplemented repeat stage. The standalone replacement compiled and failed driver integrity. The static control used switch priors, uniform origins and no events. The strong implementation uses forward-backward inference per child and side with eight states for canonical membership, reversal and remembered phase. It models bridges, anchors, both assay orderings, dropout, bias, spanning reads and local descendant evidence. It approximates sibling dependencies and omits repeat feedback into the marker smoother. The Round 0 winner matches both hashes in r1/recovered.log. Both full controls completed all 720 panels.

## Quantitative comparison

Headroom is 100 × (ceiling − oracle) / ceiling. Comparisons use unrounded values.

| Scope | Loss | Oracle | Strong | Round 0 | Ceiling | Headroom |
|---|---|---:|---:|---:|---:|---:|
| Assembly | inheritance | 0.2585061172324624 | 0.50494327935099 | 0.9849811297128545 | 0.335 | 22.83% |
| Assembly | crossover | 0.12095628783430032 | 0.22981079047875183 | 0.2145174861014399 | 0.163 | 25.79% |
| Assembly | event | 0.08905736890783118 | 0.11886954902446585 | 0.13425743793173361 | 0.116 | 23.23% |
| Assembly | call | 0.06582115300763995 | 0.08857039943885192 | 0.09958482625263038 | 0.082 | 19.73% |
| Assembly | rate | 0.017763936420345464 | 0.019911696181847335 | 0.0217489750520038 | 0.0235 | 24.41% |
| Gaps | inheritance | 0.2667668198288026 | 0.526654290247825 | 0.9922345931711142 | 0.374 | 28.67% |
| Gaps | crossover | 0.11445409419671129 | 0.2304968459032611 | 0.16981583930828748 | 0.161 | 28.91% |
| Gaps | event | 0.06530895204359195 | 0.08625995830566886 | 0.10074254879723629 | 0.087 | 24.93% |
| Gaps | call | 0.04575396914007548 | 0.06292566375633611 | 0.07132170689770671 | 0.064 | 28.51% |
| Gaps | rate | 0.016237018426382737 | 0.018008396445551248 | 0.020085863784442257 | 0.0197 | 17.58% |
| Stutter | inheritance | 0.1973770073814821 | 0.4058472189978434 | 0.9975753178218383 | 0.3 | 34.21% |
| Stutter | crossover | 0.10996963771200075 | 0.2011193780208242 | 0.15634605915778915 | 0.151 | 27.17% |
| Stutter | event | 0.11939390792002263 | 0.1551951037007478 | 0.17149184672404352 | 0.152 | 21.45% |
| Stutter | call | 0.08644592439733609 | 0.11507363286746083 | 0.12556045399118282 | 0.106 | 18.45% |
| Stutter | rate | 0.019537820573588497 | 0.021518336829149685 | 0.023344147850589286 | 0.027 | 27.64% |
| Overlap | inheritance | 0.2993783132863238 | 0.5099405754563763 | 0.9832164017583773 | 0.391 | 23.43% |
| Overlap | crossover | 0.15463035070819636 | 0.2478834650549275 | 0.2150797499503518 | 0.203 | 23.83% |
| Overlap | event | 0.09668204235953 | 0.13647896506334675 | 0.14429991551061724 | 0.122 | 20.75% |
| Overlap | call | 0.07271867612293144 | 0.10617494089834516 | 0.10783924349881796 | 0.091 | 20.09% |
| Overlap | rate | 0.017980377534867784 | 0.02017147389584621 | 0.02175903837732369 | 0.0235 | 23.49% |
| Pooled | inheritance | 0.2580208626032114 | 0.4889134663037107 | 0.9895310400646538 | 0.346 | 25.43% |
| Pooled | crossover | 0.126215951434451 | 0.2278857830186146 | 0.1907302559147397 | 0.168 | 24.87% |
| Pooled | event | 0.09375379557082707 | 0.12577673300928338 | 0.1392393677274617 | 0.117 | 19.87% |
| Pooled | call | 0.06859684260131951 | 0.09443724473766886 | 0.10231110587496073 | 0.084 | 18.34% |
| Pooled | rate | 0.01798518162635526 | 0.02001823213199679 | 0.021832509868945197 | 0.0231 | 22.14% |

## Reproduction

From the repository root, verify the freeze, build the private replay image and run the controls. The two native job directories under synth/b-verify-jobs use the task ID followed by -oracle and -nop. Each trial contains the exact results and reward under verifier. The private check.py confirms generator invariants, perfect-label zero losses, the inclusive call threshold and smallest-class tie, plus rejection of seven malformed predictions. negative.sh checks operator replacement and memory termination. See check.log and negative.log.

```bash
id=bme-130-nature-human-de-novo-mutation-rate
b=authoring/$id/b-controls/blind
sha256sum -c "$b/../final.sha256"
docker build -t "bmebench-b-$id:verify" "tasks/$id/environment"
bash "$b/run.sh" strong winner static bypass
bash "$b/negative.sh"
docker run --rm --network none -v "$PWD/tasks/$id/tests:/checks:ro" -v "$PWD/$b/check.py:/check.py:ro" -e PYTHONPATH=/checks "bmebench-b-$id:verify" python3 /check.py
docker rmi -f "bmebench-b-$id:verify" || true
```
