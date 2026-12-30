# Paired perfusion repair

The CPU-only reference runs the supplied two-element outlet relaxation and regional tracer conservation operators. The paired observations share one inlet, two transport branches, regional physiology and vascular admixture. The independent third reset probes whether the inferred storage dynamics transfer. Tail discharge, blood volume and central-volume transit time are replayed from the same parameters. The phantom is a numerical experiment with no patient data or clinical validation.

## Repair and controls

The original Docker run reproduced 132/138 passes. The first four robust steps treated initial timing and drift mismatch like detector noise. This suppressed informative frames in low-noise scans. The pilot now uses an uncertainty floor of 0.001. Subsequent block elimination narrows its cutoff after the dynamics settle, with two additional refinement passes and a near-zero lower delay bound. The spatial solve includes both neighbors and the projected motion terms in a banded information matrix. It retains measured detector noise for prior precision. No oracle inputs include seeds, regime labels, truth or ceilings.

The fixed pipeline calls both edited hooks, then the two adapted upstream modules. All five files are checked for the required edit or exact identity. Independent replay checks every output. In repair/validation.log the batched model matches 480 original scalar trajectories exactly. Maximum sensitivity discrepancy was below 3.1e-9 and the projected normal equation residual below 2.3e-15. The active floor and feasible flow-volume projection were tested separately.

## Original independent failures

The pilot uses the original five batches and unchanged limits. The table includes every original margin below 15%. Values are shown before and after the repair.

| Gate | Original | Repaired | Original ceiling | Repaired margin % |
| --- | --- | --- | --- | --- |
| 5-Passage | 0.0044676537049425195 | 0.0024776354753155224 | 0.005007 | 50.517 |
| 5-Transit | 0.00621482903192151 | 0.004010040522596842 | 0.007235 | 44.574 |
| 5-Storage | 0.00536150815264414 | 0.0022320481054683003 | 0.005146 | 56.626 |
| 5-Response | 0.009739954906120138 | 0.0031934451013676 | 0.009353 | 65.856 |
| 6-Passage | 0.0042635719400507845 | 0.0029147557988745275 | 0.004751 | 38.65 |
| 10-Passage | 0.004822967773801366 | 0.0026477951212113588 | 0.005024 | 47.297 |
| 10-Storage | 0.005880836587613568 | 0.0024290070504280133 | 0.006037 | 59.765 |
| 10-Response | 0.010195345548150839 | 0.003475029131693384 | 0.010117 | 65.652 |
| 11-Passage | 0.00520269375619017 | 0.0030301463559889727 | 0.004829 | 37.251 |
| 11-Transit | 0.0062687091960539785 | 0.004195598230950723 | 0.006559 | 36.033 |
| 11-Storage | 0.0065608060426110976 | 0.002885639515732885 | 0.005944 | 51.453 |
| 11-Response | 0.008616549474127148 | 0.0035093912681518164 | 0.007964 | 55.934 |

## Final Docker results

All 120 batches require valid shapes, finite values, normalized input, parameter bounds, positive maps, nonnegative states, independent replay and volume closure. Each full run adds 78 quantitative gates. The controls are under a-controls. The standalone estimator leaves the required hooks untouched. The static estimator uses median panels and prior maps. The independent strong control uses robust two-pulse fitting, gap interpolation, 20 spatial iterations and 17 robust Gauss–Newton steps for both runs with priors. The archived oracle tests the previous joint spatial and motion solver. Execution rejection counts as one failed check.


| Run | Reward | Passed | Failed | Seconds | Peak summed RSS bytes | Cgroup peak bytes |
| --- | --- | --- | --- | --- | --- | --- |
| dev1 | 1.0 | 198 | 0 | 103.981 | 632299520 | 527601664 |
| dev2 | 1.0 | 198 | 0 | 153.386 | 630837248 | 530157568 |
| stress1 | 1.0 | 198 | 0 | 153.031 | 628817920 | 525398016 |
| stress2 | 1.0 | 198 | 0 | 145.396 | 635424768 | 531046400 |
| nop | 0.0 | 0 | 1 | 0.0 | 0 | 18472960 |
| standalone_bypass | 0.0 | 0 | 1 | 0.0 | 0 | 18984960 |
| decoupled_or_static | 0.0 | 120 | 78 | 31.905 | 240988160 | 193429504 |
| strong_competent_baseline | 0.0 | 138 | 60 | 182.869 | 600428544 | 469078016 |
| previous_oracle | 0.0 | 146 | 52 | 153.124 | 626999296 | 524095488 |

### Failed axes by regime

| Regime | Strong baseline | Previous oracle |
| --- | --- | --- |
| Pool | Passage, Transit, Storage, Arrival, Response | Passage, Transit, Storage, Arrival, Response |
| 1 | Passage, Transit, Storage, Arrival, Response | Storage, Response |
| 2 | Passage, Transit, Storage, Arrival, Response | Storage, Response |
| 3 | Passage, Transit, Storage, Arrival, Response | Passage, Transit, Storage, Response |
| 4 | Passage, Transit, Storage, Arrival, Response | Passage, Storage, Arrival, Response |
| 5 | Passage, Storage, Arrival, Response | Passage, Transit, Storage, Arrival, Response |
| 6 | none | Passage, Storage, Response |
| 7 | Passage, Transit, Storage, Arrival, Response | Passage, Storage, Response |
| 8 | Passage, Transit, Storage, Arrival, Response | Passage, Transit, Storage, Response |
| 9 | Passage, Transit, Storage, Arrival, Response, Flow | Passage, Transit, Storage, Arrival, Response |
| 10 | Passage, Transit, Storage, Arrival, Response | Passage, Transit, Storage, Arrival, Response |
| 11 | Passage, Transit, Storage, Arrival, Response | Passage, Transit, Storage, Arrival, Response |
| 12 | Passage, Transit, Storage, Arrival, Response | Passage, Transit, Storage, Arrival, Response |

## Continuous errors and headroom

Percentages use 100 × (1 − error / ceiling). Comparisons use unrounded values. Each repeated run matched all named cases exactly. Full records are in repair/<run>/results.json.

| Gate | Limit | Development | Margin % | Stress | Margin % |
| --- | --- | --- | --- | --- | --- |
| Pool-Passage | 0.003938 | 0.0031236353 | 20.680 | 0.0031205404 | 20.758 |
| Pool-Transit | 0.00583 | 0.0045931591 | 21.215 | 0.0046743999 | 19.822 |
| Pool-Storage | 0.004292 | 0.0034281793 | 20.126 | 0.0034244964 | 20.212 |
| Pool-Arrival | 0.02174 | 0.0172294931 | 20.748 | 0.0173083324 | 20.385 |
| Pool-Response | 0.006011 | 0.0048009005 | 20.131 | 0.0047928979 | 20.265 |
| Pool-Flow | 0.076341 | 0.0603601588 | 20.933 | 0.0604236067 | 20.850 |
| 1-Passage | 0.004069 | 0.0032372797 | 20.440 | 0.0030587908 | 24.827 |
| 1-Transit | 0.005744 | 0.0045997686 | 19.920 | 0.0044507046 | 22.516 |
| 1-Storage | 0.003691 | 0.0029474244 | 20.146 | 0.0028208386 | 23.575 |
| 1-Arrival | 0.024941 | 0.0198094659 | 20.575 | 0.0190014632 | 23.814 |
| 1-Response | 0.005201 | 0.0041237676 | 20.712 | 0.0038886372 | 25.233 |
| 1-Flow | 0.076792 | 0.0604704633 | 21.254 | 0.0606664971 | 20.999 |
| 2-Passage | 0.003474 | 0.0027347765 | 21.279 | 0.0027562874 | 20.660 |
| 2-Transit | 0.005699 | 0.0044630770 | 21.687 | 0.0046755669 | 17.958 |
| 2-Storage | 0.004043 | 0.0031725662 | 21.529 | 0.0032301861 | 20.104 |
| 2-Arrival | 0.021347 | 0.0167427441 | 21.569 | 0.0168185870 | 21.213 |
| 2-Response | 0.005219 | 0.0041159056 | 21.136 | 0.0041626428 | 20.241 |
| 2-Flow | 0.075856 | 0.0604051186 | 20.369 | 0.0598478887 | 21.103 |
| 3-Passage | 0.003417 | 0.0027471032 | 19.605 | 0.0027877172 | 18.416 |
| 3-Transit | 0.005098 | 0.0040614079 | 20.333 | 0.0042555952 | 16.524 |
| 3-Storage | 0.002751 | 0.0022122103 | 19.585 | 0.0022530741 | 18.100 |
| 3-Arrival | 0.016631 | 0.0130183354 | 21.722 | 0.0138260977 | 16.866 |
| 3-Response | 0.003881 | 0.0031123455 | 19.806 | 0.0031828125 | 17.990 |
| 3-Flow | 0.076962 | 0.0608803860 | 20.896 | 0.0606529194 | 21.191 |
| 4-Passage | 0.005183 | 0.0041391344 | 20.140 | 0.0042731022 | 17.555 |
| 4-Transit | 0.006228 | 0.0049623839 | 20.321 | 0.0050458891 | 18.981 |
| 4-Storage | 0.005744 | 0.0046492489 | 19.059 | 0.0047907035 | 16.596 |
| 4-Arrival | 0.021948 | 0.0173596236 | 20.906 | 0.0182636574 | 16.787 |
| 4-Response | 0.007527 | 0.0060055219 | 20.214 | 0.0062424800 | 17.065 |
| 4-Flow | 0.076134 | 0.0600325949 | 21.149 | 0.0603889354 | 20.681 |
| 5-Passage | 0.003177 | 0.0025044909 | 21.168 | 0.0024592191 | 22.593 |
| 5-Transit | 0.005356 | 0.0041751989 | 22.046 | 0.0041745056 | 22.059 |
| 5-Storage | 0.00284 | 0.0022417447 | 21.065 | 0.0022029349 | 22.432 |
| 5-Arrival | 0.018456 | 0.0144627037 | 21.637 | 0.0144074758 | 21.936 |
| 5-Response | 0.004086 | 0.0032166773 | 21.276 | 0.0031921626 | 21.876 |
| 5-Flow | 0.075184 | 0.0589634047 | 21.575 | 0.0608823767 | 19.022 |
| 6-Passage | 0.003723 | 0.0028877689 | 22.434 | 0.0029927930 | 19.613 |
| 6-Transit | 0.005591 | 0.0043633411 | 21.958 | 0.0044684808 | 20.077 |
| 6-Storage | 0.003426 | 0.0026931241 | 21.392 | 0.0028766680 | 16.034 |
| 6-Arrival | 0.015689 | 0.0121462533 | 22.581 | 0.0128304570 | 18.220 |
| 6-Response | 0.004319 | 0.0033553334 | 22.312 | 0.0034740070 | 19.565 |
| 6-Flow | 0.075841 | 0.0593610618 | 21.730 | 0.0596052445 | 21.408 |
| 7-Passage | 0.003956 | 0.0032166376 | 18.690 | 0.0030400747 | 23.153 |
| 7-Transit | 0.006229 | 0.0050598409 | 18.770 | 0.0046081554 | 26.021 |
| 7-Storage | 0.004839 | 0.0039239939 | 18.909 | 0.0038090501 | 21.284 |
| 7-Arrival | 0.026144 | 0.0214117357 | 18.101 | 0.0200807553 | 23.192 |
| 7-Response | 0.00684 | 0.0056018957 | 18.101 | 0.0054439951 | 20.409 |
| 7-Flow | 0.076352 | 0.0608109933 | 20.354 | 0.0605865284 | 20.648 |
| 8-Passage | 0.003005 | 0.0023722998 | 21.055 | 0.0023653038 | 21.288 |
| 8-Transit | 0.005286 | 0.0041412497 | 21.656 | 0.0042244126 | 20.083 |
| 8-Storage | 0.002881 | 0.0022691374 | 21.238 | 0.0022820162 | 20.791 |
| 8-Arrival | 0.017913 | 0.0139888699 | 21.907 | 0.0144609067 | 19.271 |
| 8-Response | 0.0037 | 0.0029235311 | 20.986 | 0.0029639502 | 19.893 |
| 8-Flow | 0.076597 | 0.0608537130 | 20.553 | 0.0602611140 | 21.327 |
| 9-Passage | 0.006113 | 0.0048501796 | 20.658 | 0.0048234443 | 21.095 |
| 9-Transit | 0.007854 | 0.0061974332 | 21.092 | 0.0064273384 | 18.165 |
| 9-Storage | 0.010169 | 0.0081936813 | 19.425 | 0.0079326399 | 21.992 |
| 9-Arrival | 0.032183 | 0.0254833736 | 20.817 | 0.0254692320 | 20.861 |
| 9-Response | 0.015417 | 0.0125322043 | 18.712 | 0.0121880630 | 20.944 |
| 9-Flow | 0.076215 | 0.0602851470 | 20.901 | 0.0605254727 | 20.586 |
| 10-Passage | 0.003582 | 0.0027638427 | 22.841 | 0.0029341033 | 18.088 |
| 10-Transit | 0.005432 | 0.0041333536 | 23.907 | 0.0045921574 | 15.461 |
| 10-Storage | 0.003288 | 0.0025068330 | 23.758 | 0.0027243014 | 17.144 |
| 10-Arrival | 0.01817 | 0.0139737726 | 23.094 | 0.0151931129 | 16.384 |
| 10-Response | 0.004728 | 0.0035982039 | 23.896 | 0.0038804558 | 17.926 |
| 10-Flow | 0.076811 | 0.0611661091 | 20.368 | 0.0607821446 | 20.868 |
| 11-Passage | 0.003476 | 0.0028062620 | 19.267 | 0.0026969880 | 22.411 |
| 11-Transit | 0.005285 | 0.0040568093 | 23.239 | 0.0042813537 | 18.990 |
| 11-Storage | 0.003304 | 0.0027059311 | 18.101 | 0.0025702826 | 22.207 |
| 11-Arrival | 0.013984 | 0.0114527075 | 18.101 | 0.0106509839 | 23.834 |
| 11-Response | 0.004045 | 0.0032574675 | 19.469 | 0.0031588821 | 21.906 |
| 11-Flow | 0.076995 | 0.0604617972 | 21.473 | 0.0603887371 | 21.568 |
| 12-Passage | 0.004077 | 0.0032238479 | 20.926 | 0.0032586607 | 20.072 |
| 12-Transit | 0.006121 | 0.0049040446 | 19.882 | 0.0048886391 | 20.133 |
| 12-Storage | 0.004537 | 0.0036222565 | 20.162 | 0.0036012615 | 20.625 |
| 12-Arrival | 0.033604 | 0.0269043319 | 19.937 | 0.0266972601 | 20.553 |
| 12-Response | 0.007183 | 0.0057679522 | 19.700 | 0.0057366870 | 20.135 |
| 12-Flow | 0.076358 | 0.0606311167 | 20.596 | 0.0604954221 | 20.774 |

## Calibration, independence and runtime

The acquisition settings, scoring definitions and original 60 cases are preserved. Another five independent batches per regime reduce sampling variance. The ten-batch development suite uses seeds [837191,i,k] and [6098341,i,k] with i zero-based and k from 0 through 4. Initial single-suite calibration left one transit margin at 13.95% on an additional sample. That sample (2184967) is calibration data. The final limits use the mean of these two ten-batch estimates at a 21% target with a development margin guard (repair/calibrate.py). No solver logic changed for the second calibration. The stress suite uses [37052691,i,k] for k from 0 through 9, generated after freezing the limits. It contributes no calibration data. All six pooled axes bind on both suites. Individual caps independently reject failure even if every pooled axis passes.

The toolchain is the authorized ARM64 CPU base with no downloads. Reproduce with bash repair/verify.sh and bash repair/native.sh from this private directory. The former uses the prescribed dev tag with two CPUs, no network, a 3 GiB cgroup and automatic container removal. The latter uses separate Harbor job directories. Run python3 -B audit.py for the anonymity, license and limit cross-check. Remove the local dev image after verification.

During heavy concurrent host load earlier overlapping runs took 183.48 s (development) and 181.01 s (stress), above the 120 s target. Their complete cases are retained in repair/pre-final. A separate busy Harbor trial took 129.48 grading seconds and scored 1.0. See repair/busy-oracle.job. The consecutive Docker reference timings use the performance cores (5–9 and 15–19) with the same two-CPU quota. Harbor uses default scheduling. Host timing is not a quality score. The table reports the consecutive reruns.


## Timeout verification

The four replication runs span a change in deadlines only. Harbor now reserves 900 s, including 880 s for the grading process and 865 s for batch execution. The two development replicas, first stress replica and control table used the shorter initial timeout. No limit, scoring rule, acquisition, worker or oracle changed. Each replica must clear the fourfold timeout guard. The separate timing check compares every named case after the deadline change and records elapsed and aggregate CPU time separately. CPU time includes interpreter startup and cgroup overhead.

| Suite | Elapsed seconds | CPU seconds | Timeout ratio | Within 120 s elapsed |
| --- | --- | --- | --- | --- |
| dev | 135.281 | 89.513 | 6.65 | False |
| stress | 74.659 | 86.335 | 12.05 | True |
| dev-repeat | 105.917 | 89.968 | 8.5 | True |

## Harbor 0.28.0

Native Docker trials completed without exceptions. The oracle received 1.0 in 112.068 grading seconds and nop received 0.0 in 0.002 grading seconds. See repair/native.log and the two job pointers.
