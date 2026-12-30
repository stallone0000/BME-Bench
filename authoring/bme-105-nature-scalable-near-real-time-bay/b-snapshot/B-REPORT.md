# Independent grading report

**Decision — needs_a_repair.** A 64-start greedy selection and single-exchange solver scored 1.0 twice. It uses all five features and no oracle code. This finding applies to this independent workload distribution. It does not contradict results measured on the earlier calibration suite.

## Scope and independence

All 17 public manifest entries matched. Review found no identifying publication references, individual authors, private paths, hosts or mirrors. The institutional license is retained. The authorized compbio-gpu ARM64 image runs as root. The contract calls for CPU only. The real C++ tree, population model, event sweep and driver remain linked.

I moved the previous tests unopened to prior-b and wrote the generator, independent reference and verifier before reading the solution. The first run exposed a serialization defect. The generator emitted seven groups for headers declaring five or six. I fixed the slice and asserted header consistency. Initial and corrected hashes are in b-controls. Seeds, thresholds and scoring stayed fixed. All reported results use the corrected freeze. Prior Harbor directories were renamed with timestamp suffixes.

## Verification

Each of 12 independently launched ensembles contributes equally to the pooled result. All 12 and the pooled row are mandatory. The reference intersects ancestor paths before masking, sums upstream flip parity, splits intervals at knots and events, and integrates inverse size analytically. The merger density counts all branches. Attachment updates only visible branches from a unit stem mass. The grader uses independent normalized weights, period means, full-ensemble centers and all ordered early/late products. It averages normalized squared errors at F, 2F and 4F with equal weight.

Seeds start at 891073 plus case index, with separate deterministic topology streams. Regimes cover staggered sampling, staircase knot mergers, nested and tied marks, missing subtrees, a 256-flip edge, nearly flat logs at shifted dates, a population trough, recurrent flips, simultaneous events, pre-root probes, mixed curve families and the maximum draw, tip and probe counts. Every case includes repeated probes.

Protected files are hashed before fresh compilation. A pre-initialization syscall filter blocks common file, process and network operations. These checks do not establish security against arbitrary native code. Per-process limits are 2 GiB address space and 32 MiB output, with 100 seconds for compilation and 30 per case. Controls use 3 GiB containers. The verifier rejects crashes, timeouts and malformed output. Separate parser checks rejected nonfinite values, duplicate and out-of-range indices, short rows and trailing output. Invalid biological input has no contractual behavior and was excluded.

## Native Harbor 0.28.0

| Agent | Reward | Trial seconds | Verification seconds | Exceptions |
|---|---:|---:|---:|---:|
| oracle | 1.0 | 39.267399 | 22.807778 | 0 |
| nop | 0.0 | 22.351306 | 6.300411 | 0 |

The 600-second timeout permits 26.31 times the measured oracle verification duration. Peak child RSS including compilation was 156384 KiB.

## Control matrix

The bypass compiles separately and emits fabricated rows through a replaced driver. Integrity validation stops it before scoring. Decoupled solves the biology and takes the first indices. Balanced replays the archived four-axis winner unchanged. The updated solver extends that independent implementation to all five Gram matrices and the current group ceilings. It greedily builds a permutation from perturbed starts, minimizes the sum of squared scaled losses across the three nested prefixes by best single exchanges, then picks the best of 64 starts. Repeat uses a fresh build. Run check.sh from the repository root with bash and the control name, passing the strong source directory as the second argument for repeat.

| Run | Pass | Fail | Reward | Failed rows by axis L/M/D/C/X |
|---|---:|---:|---:|---|
| oracle | 13 | 0 | 1.0 | 0/0/0/0/0 |
| nop | 0 | 13 | 0.0 | 13/13/13/13/13 |
| standalone-bypass | 0 | 13 | 0.0 | 13/13/13/13/13 |
| decoupled | 0 | 13 | 0.0 | 13/13/13/13/13 |
| balanced | 7 | 6 | 0.0 | 0/1/0/0/6 |
| strong-competent-baseline | 13 | 0 | 1.0 | 0/0/0/0/0 |
| repeat | 13 | 0 | 1.0 | 0/0/0/0/0 |

Blocked or unavailable rows count as failed. The updated baseline reproduced all penalties exactly. L, M, D, C and X denote lineage, marker, dispersion, change and covariance.

## Numerical checks

| Quantity | Worst oracle error | Ceiling | Margin |
|---|---:|---:|---:|
| density | 4.679867604551191e-12 | 2e-08 | 99.9766% |
| joint | 2.7755575615628914e-15 | 2e-09 | 99.9999% |
| mass | 1.6653345369377348e-15 | 1e-10 | 99.9983% |
| range | 0.0 | 1e-12 | 100.0000% |

## Continuous penalties

Margin equals 100 × (1 − oracle / ceiling). The last row of each axis across cases is represented by the pooled comparison.

| Regime | Axis | Oracle | Strong | Ceiling | Margin |
|---|---|---:|---:|---:|---:|
| serial | lineage | 0.005305743727491198 | 0.007927787819644079 | 0.022 | 75.88% |
| serial | marker | 0.002597924517418081 | 0.0020179478086599007 | 0.0127 | 79.54% |
| serial | dispersion | 0.010041933335420382 | 0.02907215947433542 | 0.1028 | 90.23% |
| serial | change | 0.004413562357899254 | 0.0033331050485242973 | 0.0264 | 83.28% |
| serial | covariance | 0.05023024065145328 | 0.05994127089172124 | 0.2618 | 80.81% |
| knot-mergers | lineage | 0.003425278643225574 | 0.008866981511323445 | 0.031 | 88.95% |
| knot-mergers | marker | 0.0022332433263491367 | 0.00214032075502089 | 0.0122 | 81.69% |
| knot-mergers | dispersion | 0.0189741778027788 | 0.03369138081061055 | 0.1304 | 85.45% |
| knot-mergers | change | 0.003520506772440778 | 0.005429093547705523 | 0.0237 | 85.15% |
| knot-mergers | covariance | 0.05493290043200408 | 0.11079192932677902 | 0.3185 | 82.75% |
| nested-marks | lineage | 0.004632665260045658 | 0.014311726089626184 | 0.034 | 86.37% |
| nested-marks | marker | 0.0021847668872941404 | 0.0038775257149192177 | 0.012 | 81.79% |
| nested-marks | dispersion | 0.018094808798058328 | 0.04597814807330062 | 0.1401 | 87.08% |
| nested-marks | change | 0.0051473164539877795 | 0.006925484733222835 | 0.0306 | 83.18% |
| nested-marks | covariance | 0.06124974710664847 | 0.13515341751462728 | 0.3227 | 81.02% |
| pruned | lineage | 0.007507059671778196 | 0.011141298357753541 | 0.022 | 65.88% |
| pruned | marker | 0.00527860324360241 | 0.0075067366769128825 | 0.0127 | 58.44% |
| pruned | dispersion | 0.03351820980001085 | 0.06867408369386062 | 0.1028 | 67.39% |
| pruned | change | 0.005438988689654353 | 0.005667881692325558 | 0.0264 | 79.40% |
| pruned | covariance | 0.0928644973642606 | 0.1811714603895521 | 0.2618 | 64.53% |
| switch-burst | lineage | 0.008355975664065167 | 0.011405337357635777 | 0.031 | 73.05% |
| switch-burst | marker | 0.004277486302623185 | 0.002610720465670992 | 0.0122 | 64.94% |
| switch-burst | dispersion | 0.029538829896748026 | 0.032838864758017956 | 0.1304 | 77.35% |
| switch-burst | change | 0.004772068010220056 | 0.0024491065928090782 | 0.0237 | 79.86% |
| switch-burst | covariance | 0.07378100187806576 | 0.09580931870503512 | 0.3185 | 76.83% |
| remote-dates | lineage | 0.002265330281310366 | 0.005030776079245167 | 0.034 | 93.34% |
| remote-dates | marker | 0.0019441677178635103 | 0.001955591056625005 | 0.012 | 83.80% |
| remote-dates | dispersion | 0.015709120224878765 | 0.03058285596933191 | 0.1401 | 88.79% |
| remote-dates | change | 0.0035039229115768557 | 0.0039695034839813135 | 0.0306 | 88.55% |
| remote-dates | covariance | 0.03606608568302972 | 0.06607384330112241 | 0.3227 | 88.82% |
| bottleneck | lineage | 0.007476773308362789 | 0.009787376634660902 | 0.022 | 66.01% |
| bottleneck | marker | 0.004037317471481216 | 0.005066905613877412 | 0.0127 | 68.21% |
| bottleneck | dispersion | 0.0327774730103035 | 0.04444439071117057 | 0.1028 | 68.12% |
| bottleneck | change | 0.005509570449207008 | 0.006960555177152925 | 0.0264 | 79.13% |
| bottleneck | covariance | 0.08659886227968173 | 0.13910899212604036 | 0.2618 | 66.92% |
| recurrent | lineage | 0.005061364617903424 | 0.00997594306495462 | 0.031 | 83.67% |
| recurrent | marker | 0.0031490673964487403 | 0.002676195454032353 | 0.0122 | 74.19% |
| recurrent | dispersion | 0.009921078072457155 | 0.026524146655295622 | 0.1304 | 92.39% |
| recurrent | change | 0.0011619337643026893 | 0.001396016840831039 | 0.0237 | 95.10% |
| recurrent | covariance | 0.04104338753022921 | 0.06511294351399706 | 0.3185 | 87.11% |
| coincident | lineage | 0.002179458511290908 | 0.005023018801071721 | 0.034 | 93.59% |
| coincident | marker | 0.0022858841947728625 | 0.0026180109055223898 | 0.012 | 80.95% |
| coincident | dispersion | 0.017421311754701265 | 0.026925930833448842 | 0.1401 | 87.57% |
| coincident | change | 0.0025562643881073704 | 0.002056577457559718 | 0.0306 | 91.65% |
| coincident | covariance | 0.026592795509887395 | 0.0609665092368941 | 0.3227 | 91.76% |
| stem | lineage | 0.0015346541749087115 | 0.0027497342412431004 | 0.022 | 93.02% |
| stem | marker | 0.0005348364937802127 | 0.0016293171765672531 | 0.0127 | 95.79% |
| stem | dispersion | 0.010207388079537753 | 0.02850655216886158 | 0.1028 | 90.07% |
| stem | change | 0.0024671866529269323 | 0.005666465151059618 | 0.0264 | 90.65% |
| stem | covariance | 0.022487219793509636 | 0.044552748094962104 | 0.2618 | 91.41% |
| mixed-curves | lineage | 0.0075383375001454485 | 0.008381267804645598 | 0.031 | 75.68% |
| mixed-curves | marker | 0.0031243355905980603 | 0.002803708779415546 | 0.0122 | 74.39% |
| mixed-curves | dispersion | 0.02206059639486932 | 0.05136927785169563 | 0.1304 | 83.08% |
| mixed-curves | change | 0.0035246820197142783 | 0.006418255725350093 | 0.0237 | 85.13% |
| mixed-curves | covariance | 0.06126008629388688 | 0.11608916364346593 | 0.3185 | 80.77% |
| wide | lineage | 0.006436748758961712 | 0.00943258482782785 | 0.034 | 81.07% |
| wide | marker | 0.0035566010273548093 | 0.0028099327422569167 | 0.012 | 70.36% |
| wide | dispersion | 0.015342698675146387 | 0.03136716248089685 | 0.1401 | 89.05% |
| wide | change | 0.0035342550786994025 | 0.003394998820756077 | 0.0306 | 88.45% |
| wide | covariance | 0.04692271467457043 | 0.07000984133197585 | 0.3227 | 85.46% |
| pooled | lineage | 0.005143282509957429 | 0.008669486049136 | 0.0224 | 77.04% |
| pooled | marker | 0.0029336861807988637 | 0.00314274276245673 | 0.0096 | 69.44% |
| pooled | dispersion | 0.019467302153742545 | 0.037497912790068845 | 0.1048 | 81.42% |
| pooled | change | 0.003795854795728063 | 0.004472253689273172 | 0.021 | 81.92% |
| pooled | covariance | 0.05450246159976893 | 0.09539845317301437 | 0.24 | 77.29% |

Minimum oracle panel margin was 58.44%. Each ensemble draws equal numbers from F latent topology modes. That structure can make stratification unusually effective. Future calibration should include unequal mode frequencies and greater within-mode variation, then validate the ceilings on fresh ensembles against this passing control. Preserve the biological and numerical requirements.
