# Role A repair verification

The previous independent Preferred control passed all 91 checks. Its fresh-row preference resolved serial births without estimating patient motion. The revised benchmark tests the error in consecutive center displacements relative to the scanner edge spread. It retains all five previous losses and both detection vetoes. Each of the 12 regimes contributes two volumes from each of four specified acquisition bands, including low enhancement and broad blur. Both the pooled observations and each regime must pass. There are 104 vetoes, 96 volumes, 576 nodes and 1,728 planes per run.

## Critical path

The protected source gathers proposals, prepends propagated queries and reference points, executes masked PyTorch attention and applies the reference-box transform. Query projections supply adjacent-plane affinity. The single-direction hook commits IDs on each slice and passes the retained queries into the next decoder call. Protected hashes and worker counters cover the fixed loop and operators. A standalone program is never invoked. The worker sees images and proposals without truth labels. The checks guard ordinary interface changes and bypasses. They do not sandbox malicious root code.

The oracle estimates additive detector offsets and fits blurred eccentric sections against local background. It discounts samples where another focus explains the signal. Online phase tests, affinity and one-to-one assignment govern termination, continuation and birth. Finalization fits a shared displacement with confidence weighting, separate oblique trajectories and continuous section sizes using a finer phase grid. The two tubular mimics are useful motion observations even when rejected as target nodes. See PROVENANCE.md for the fixed source mapping and limits of the phantom adaptation.

## Validation design

Development uses seed family 316207. Independent calibration uses 87254163 with mirrored anatomy, reversed motion and different timing and background. Its initial worst diameter and excess margins were below 15%. Neighbor censoring reduced worst diameter from 0.054976 to 0.047216 mm. The final regional excess limit moved from 0.0098 to 0.0100. Regional diameter tightened from 0.0615 to 0.0578 mm. An intermediate draw (blind, 59031299) informed two further adjustments. The pooled excess ceiling moved from 0.0082 to 0.0081 and the regional displacement limit from 0.0515 to 0.04895. The final unseen holdout uses seed family 61472801 with image row reflection, reversed motion, a shifted step interval and changed background. The oracle parameters were frozen before both draws. All share a renderer. These are numerical stress tests without patient validation.

The original independent draw is retained separately as a regression test. It samples only fine pitches and high enhancement and does not follow the revised balanced acquisition contract. Its margins are reported separately from calibration. The four frozen files in round3/original match the independent SHA-256 record. The replay uses the original phantom with the new grader in round3/locked-scaleoriginal.

## Oracle

All six binding pooled limits have 19.87–22.73% margin on development and 18.84–23.73% on the frozen holdout. Across the four balanced suites, the smallest regional margin for each metric is between 15% and 24%. On the holdout alone the additional regional safeguards for excess, center, diameter and boundary change have 24.01–27.83% margin. Their pooled limits bind sooner. The original fine-only regression is outside the balanced distribution and has larger margins.

Margins are 100 × (1 − value / limit). Each regional row uses that metric’s maximum over twelve regimes. Counts show actual integer events against 5% of truth count. Metrics are compared before rounding. Drift denotes center displacement error in edge spread units.

### dev 

| Metric | Pool | Limit | Margin % | Worst regime | Value | Limit | Margin % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| missed | 0.0108182877 | 0.014 | 22.73 | streak | 0.012417537 | 0.0158 | 21.41 |
| excess | 0.0064901336 | 0.0081 | 19.87 | streak | 0.00762199383 | 0.01 | 23.78 |
| center | 0.0251158383 | 0.032 | 21.51 | streak | 0.0320979653 | 0.0408 | 21.33 |
| diameter | 0.0419752328 | 0.054 | 22.27 | motion | 0.0444173748 | 0.0578 | 23.15 |
| change | 0.027078296 | 0.0345 | 21.51 | streak | 0.0306740801 | 0.038 | 19.28 |
| drift | 0.0320355124 | 0.041 | 21.86 | streak | 0.041024675 | 0.04895 | 16.19 |
| misses | 0 | 28.8 | 100.00 | thin | 0 | 2.4000000000000004 | 100.00 |
| false_positives | 0 | 28.8 | 100.00 | thin | 0 | 2.4000000000000004 | 100.00 |

### independent 

| Metric | Pool | Limit | Margin % | Worst regime | Value | Limit | Margin % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| missed | 0.0110524588 | 0.014 | 21.05 | dropout | 0.0124300764 | 0.0158 | 21.33 |
| excess | 0.00653816456 | 0.0081 | 19.28 | streak | 0.00844204767 | 0.01 | 15.58 |
| center | 0.0254794086 | 0.032 | 20.38 | streak | 0.032824973 | 0.0408 | 19.55 |
| diameter | 0.0433829853 | 0.054 | 19.66 | dropout | 0.047215544 | 0.0578 | 18.31 |
| change | 0.0277130646 | 0.0345 | 19.67 | streak | 0.0316565209 | 0.038 | 16.69 |
| drift | 0.0335277638 | 0.041 | 18.22 | streak | 0.0415771238 | 0.04895 | 15.06 |
| misses | 0 | 28.8 | 100.00 | thin | 0 | 2.4000000000000004 | 100.00 |
| false_positives | 0 | 28.8 | 100.00 | thin | 0 | 2.4000000000000004 | 100.00 |

### blind 

| Metric | Pool | Limit | Margin % | Worst regime | Value | Limit | Margin % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| missed | 0.0108419245 | 0.014 | 22.56 | streak | 0.0125964733 | 0.0158 | 20.28 |
| excess | 0.00621831307 | 0.0081 | 23.23 | thick | 0.00784975564 | 0.01 | 21.50 |
| center | 0.024699308 | 0.032 | 22.81 | streak | 0.0316841731 | 0.0408 | 22.34 |
| diameter | 0.0419566281 | 0.054 | 22.30 | streak | 0.0451742765 | 0.0578 | 21.84 |
| change | 0.0269904359 | 0.0345 | 21.77 | streak | 0.0289287593 | 0.038 | 23.87 |
| drift | 0.0324394712 | 0.041 | 20.88 | streak | 0.0372031202 | 0.04895 | 24.00 |
| misses | 0 | 28.8 | 100.00 | thin | 0 | 2.4000000000000004 | 100.00 |
| false_positives | 0 | 28.8 | 100.00 | thin | 0 | 2.4000000000000004 | 100.00 |

### holdout 

| Metric | Pool | Limit | Margin % | Worst regime | Value | Limit | Margin % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| missed | 0.0107865219 | 0.014 | 22.95 | streak | 0.0120104949 | 0.0158 | 23.98 |
| excess | 0.00637050817 | 0.0081 | 21.35 | streak | 0.00721767305 | 0.01 | 27.82 |
| center | 0.0250659637 | 0.032 | 21.67 | streak | 0.0305959883 | 0.0408 | 25.01 |
| diameter | 0.0411883619 | 0.054 | 23.73 | streak | 0.0431493587 | 0.0578 | 25.35 |
| change | 0.0270601355 | 0.0345 | 21.56 | succession | 0.0288755814 | 0.038 | 24.01 |
| drift | 0.0332749679 | 0.041 | 18.84 | streak | 0.0383262286 | 0.04895 | 21.70 |
| misses | 0 | 28.8 | 100.00 | thin | 0 | 2.4000000000000004 | 100.00 |
| false_positives | 0 | 28.8 | 100.00 | thin | 0 | 2.4000000000000004 | 100.00 |

### scaleoriginal 

| Metric | Pool | Limit | Margin % | Worst regime | Value | Limit | Margin % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| missed | 0.00568831587 | 0.014 | 59.37 | streak | 0.00730703543 | 0.0158 | 53.75 |
| excess | 0.00396768453 | 0.0081 | 51.02 | streak | 0.00556872957 | 0.01 | 44.31 |
| center | 0.013881039 | 0.032 | 56.62 | streak | 0.0218419898 | 0.0408 | 46.47 |
| diameter | 0.0270672508 | 0.054 | 49.88 | streak | 0.0305536609 | 0.0578 | 47.14 |
| change | 0.0206713631 | 0.0345 | 40.08 | streak | 0.0233234285 | 0.038 | 38.62 |
| drift | 0.0275651773 | 0.041 | 32.77 | streak | 0.0381836634 | 0.04895 | 21.99 |
| misses | 0 | 28.8 | 100.00 | thin | 0 | 2.4000000000000004 | 100.00 |
| false_positives | 0 | 28.8 | 100.00 | thin | 0 | 2.4000000000000004 | 100.00 |

## Docker execution

| Oracle run | Reward | Checks | Docker wall s | Worker s | Container peak bytes |
| --- | --- | --- | --- | --- | --- |
| dev1 | 1.0 | 104/104 | 48.957 | 41.176 | 499654656 |
| dev2 | 1.0 | 104/104 | 51.357 | 42.114 | 499974144 |
| independent1 | 1.0 | 104/104 | 51.041 | 42.602 | 498900992 |
| independent2 | 1.0 | 104/104 | 56.977 | 48.38 | 499003392 |
| blind1 | 1.0 | 104/104 | 54.497 | 45.49 | 499916800 |
| blind2 | 1.0 | 104/104 | 58.099 | 50.1 | 499875840 |
| holdout1 | 1.0 | 104/104 | 48.586 | 41.854 | 499433472 |
| holdout2 | 1.0 | 104/104 | 52.463 | 44.235 | 499605504 |
| scaleoriginal1 | 1.0 | 104/104 | 34.415 | 26.53 | 499027968 |
| scaleoriginal2 | 1.0 | 104/104 | 50.568 | 42.446 | 498765824 |

Each pair returned identical case values and verdicts. Times and cgroup peaks are observational. The CPU path uses two allocated cores and one numerical thread in the ARM64 imaging base with networking disabled and 3 GiB cgroup memory. No GPU, weights or downloads are needed. The blank smoke, all 96 perfect-truth cases and a known one-pixel displacement passed in Docker. The audit also exercised missing and spurious objects, support, duplicate rows, NaNs, overlap and field bounds.

## Controls

Preferred and Line are byte-identical copies of both reviewed modules. The static control links detections by overlap. The archived strong control fits nonlinear section edges and uses assignment and taper decisions. Local centers removes shared motion and trajectory fitting from the repaired oracle while preserving sizes and associations. Nop and standalone leave the installed callbacks untouched. Empty measurement denominators fail. Regime counts exclude the pool.

| Suite | Control | Reward | Pass | Fail | Failed regimes | Regimes failing ≥2 metrics | Pooled failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | nop | 0.0 | 13 | 91 | 12 | 12 | missed, excess, center, diameter, change, drift, misses |
| dev | standalone_bypass | 0.0 | 13 | 91 | 12 | 12 | missed, excess, center, diameter, change, drift, misses |
| dev | decoupled_or_static | 0.0 | 16 | 88 | 12 | 12 | missed, excess, center, diameter, change, drift, false_positives |
| dev | strong_competent_baseline | 0.0 | 26 | 78 | 12 | 12 | missed, excess, center, diameter, change, drift |
| dev | local_centers | 0.0 | 76 | 28 | 12 | 10 | excess, center, change, drift |
| dev | preferred | 0.0 | 75 | 29 | 12 | 8 | excess, center, change, drift |
| dev | line | 0.0 | 75 | 29 | 12 | 8 | excess, center, change, drift |
| holdout | preferred | 0.0 | 76 | 28 | 12 | 9 | excess, center, change, drift |
| holdout | line | 0.0 | 73 | 31 | 12 | 9 | missed, excess, center, change, drift |
| scaleoriginal | preferred | 0.0 | 98 | 6 | 4 | 1 | drift |
| scaleoriginal | line | 0.0 | 97 | 7 | 5 | 1 | drift |

## Displacement regression

The old draw has one long vessel. The replay of Preferred reproduces the reported pooled boundary change, including the serial-pair recovery. The table below shows how displacement distinguishes it even on that easier distribution.

| Suite | Candidate | Boundary change mm | Center displacement error | Succession missed area |
| --- | --- | --- | --- | --- |
| dev | oracle | 0.02707829602218354 | 0.03203551239395296 | 0.010057830998802052 |
| dev | line | 0.04027995202105242 | 0.07112324523407193 | 0.019452971289768174 |
| dev | preferred | 0.03997897797641064 | 0.0717329901626343 | 0.011473800268359964 |
| holdout | oracle | 0.027060135548657514 | 0.03327496790517516 | 0.010724098919838486 |
| holdout | line | 0.04035186335839695 | 0.07014498698605501 | 0.028184880641796212 |
| holdout | preferred | 0.03942708063340712 | 0.0702295594809304 | 0.012619346229326003 |
| scaleoriginal | oracle | 0.02067136312842882 | 0.02756517731305854 | 0.005216626002387454 |
| scaleoriginal | line | 0.02550651791680043 | 0.050879048596805906 | 0.04636365389709894 |
| scaleoriginal | preferred | 0.025495608955839855 | 0.05086863028095532 | 0.005617765822686281 |

## Reproduction

Build the environment with the prescribed dev tag. In round3 run `./run oracle replay` or replace oracle by any control name in the development table. Supply an absolute third argument pointing to locked-holdout, locked-blind, locked-independent or locked-scaleoriginal to change fixtures. The runner uses disposable Docker containers. Raw logs and complete per-regime values are under round3/logs/locked-*/results.json. The grader and public thresholds are identical across these runs.

