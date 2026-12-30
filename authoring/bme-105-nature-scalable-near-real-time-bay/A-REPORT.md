# Role A repair · weighted progressive display

## Execution

The immutable C++ driver constructs dated cell trees and both demographic models. The editable traversal marks full-tree MRCAs and carries recurrent marker switches through visible subtrees. The installed event sweep integrates exposure between events and propagates joint probabilities. The serial coalescent density counts all branches even when a marker is missing. The ratio of densities changes the target distribution of histories. A separate Python event sweep checks each draw, then scores the submitted panel using independent reference values.

Every prefix keeps the prior loaded IDs. Display weights can change with cache size, subject to positive floors and caps. One vector must simultaneously represent the lineage, marker, dispersion, temporal change and covariance features (L, M, D, T, C). The reference constructs centered inner products, explores replacements with bounded mass transfers, refines each prefix and compares six complete loading paths. It uses one fixed scale vector and seed across all inputs. There are no case lookups. The existing 12 regimes are unchanged.

The original deep solver reproduced its 13/13 pass under the previous ceilings with uniform display weights. The final deep1024 replay uses the same three C++ files from B. The strong control uses the new public limits, 1,024 randomized greedy starts, exact single exchanges across all prefixes and five axes, then box-constrained quadratic reweighting on every candidate prefix before ranking complete panels. Static selects the highest corrected weights after accurate reconstruction. The standalone Python solver computes its own curves and panel on the smoke input and leaves the linked modules untouched.

## Docker evidence

ARM64 image 4d7883ddbd1578a7843f5ebdae6bf5eeb0a79dbe35e283a4c89b77d4470c1c26. Fresh network-disabled CPU containers with two CPUs, 3 GiB memory and swap total, automatic removal. Both starter and oracle passed make smoke. Reproduce after building the specified dev tag with repair3/run followed by the run names below. Logs, cgroup peaks and verifier JSON reside under repair3/<run>.

|Run|Reward|Passed / 13|Failed regimes|Regimes failing ≥2 axes|Elapsed s|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|
|oracle1|1.0|13|0|0|34|145.18|
|oracle2|1.0|13|0|0|30|144.96|
|nop|0.0|0|12|12|5|143.94|
|standalone_bypass|0.0|0|12|12|6|145.13|
|decoupled_or_static|0.0|0|12|12|6|144.33|
|deep1024|0.0|0|12|12|27|151.61|
|strong_competent_baseline|0.0|1|11|10|32|153.08|

All numerical results and decisions matched across two consecutive oracle runs. Allowing one second for timer granularity gives at least 17.1× timeout margin. The slowest single oracle case took 3.541 s of 30 s.

## Quantitative locks

Each cell gives the maximum oracle penalty in the stated scope, its ceiling and percent headroom (100 × (1 − value / ceiling)). The pooled row uses means. Scope maxima allow easier individual regimes to sit below the binding worst case. Ceilings are rounded upward to six decimals after multiplying calibration values by 1.23.

|Scope|L|M|D|T|C|
|---|---|---|---|---|---|
|D<224 F6–7|0.000616753 / 0.000759 / 18.74%|0.000439064 / 0.000541 / 18.84%|0.014201311 / 0.017468 / 18.70%|0.000466243 / 0.000574 / 18.77%|0.011411025 / 0.014036 / 18.70%|
|D<224 F8–9|0.000777809 / 0.000957 / 18.72%|0.001665848 / 0.002049 / 18.70%|0.017481653 / 0.021503 / 18.70%|0.000819633 / 0.001009 / 18.77%|0.017033266 / 0.020951 / 18.70%|
|D<224 F10–11|0.000290179 / 0.000357 / 18.72%|0.000788240 / 0.000970 / 18.74%|0.007369338 / 0.009065 / 18.71%|0.000184182 / 0.000227 / 18.86%|0.011343135 / 0.013953 / 18.70%|
|D<224 F12|0.000383957 / 0.000473 / 18.83%|0.000860038 / 0.001058 / 18.71%|0.010782839 / 0.013263 / 18.70%|0.000112113 / 0.000138 / 18.76%|0.007866867 / 0.009677 / 18.71%|
|D≥224|0.000795284 / 0.000979 / 18.77%|0.001648045 / 0.002028 / 18.74%|0.020832872 / 0.025625 / 18.70%|0.000853077 / 0.001050 / 18.75%|0.042026836 / 0.051694 / 18.70%|
|Pooled|0.000404894 / 0.000499 / 18.86%|0.000849342 / 0.001045 / 18.72%|0.010273281 / 0.012637 / 18.70%|0.000312646 / 0.000385 / 18.79%|0.011470015 / 0.014109 / 18.70%|

|Hard numerical check|Worst error|Limit|Margin|
|---|---:|---:|---:|
|Log ratio|6.43585e-12|2e-08|99.968%|
|Joint probability|7.43849e-15|2e-09|100.000%|
|Probability sum|1.33227e-15|1e-10|99.999%|
|Probability range|0|1e-12|100.000%|

Immutable hashes, compilation, execution, finite outputs, dimensions, unique in-range IDs and weight checks passed in 12/12 regimes per oracle. These are mandatory gates without a tradeoff allowance. Each weight block must sum to one within 1e−10 and respect [0.1/k, 3/k] within 1e−12.

## Control failures

Letters denote failed quality axes. N denotes numerical failure. A dash means pass.

|Regime|nop|standalone|static|deep1024|strong|
|---|---|---|---|---|---|
|synchronous|LMDTCN|LMDTCN|LMDTC|LMT|–|
|serial|LMDTCN|LMDTCN|LMDTC|LMDTC|LMDTC|
|nested|LMDTCN|LMDTCN|LMDTC|LMDTC|LMDC|
|attrition|LMDTCN|LMDTCN|LMDTC|LMDTC|LMDTC|
|bursts|LMDTCN|LMDTCN|LMDTC|LMDTC|LDTC|
|bottleneck|LMDTCN|LMDTCN|LMDTC|LMDTC|MC|
|plateau|LMDTCN|LMDTCN|LMDTC|LMDTC|LMDTC|
|offset|LMDTCN|LMDTCN|LMDTC|LMDTC|LMDTC|
|ties|LMDTCN|LMDTCN|LMDTC|LMDT|DTC|
|reversals|LMDTCN|LMDTCN|LMDTC|LMDTC|LMDTC|
|sparse|LMDTCN|LMDTCN|LMDTC|LMDTC|MD|
|radiation|LMDTCN|LMDTCN|LMDTC|LMDT|D|
|pooled|LMDTC|LMDTC|LMDTC|LMDTC|LMDTC|

|Pooled|L|M|D|T|C|
|---|---:|---:|---:|---:|---:|
|oracle1|0.000404894|0.000849342|0.010273281|0.000312646|0.011470015|
|oracle2|0.000404894|0.000849342|0.010273281|0.000312646|0.011470015|
|nop|1.029124188|0.446322071|0.929790706|0.484481170|1.106255772|
|standalone_bypass|1.029124188|0.446322071|0.929790706|0.484481170|1.106255772|
|decoupled_or_static|4.546327517|3.232156809|4.793689176|1.528885677|0.769188033|
|deep1024|0.007407001|0.006481241|0.043945753|0.008333721|0.057687372|
|strong_competent_baseline|0.001175624|0.002220526|0.056116295|0.000952517|0.051662059|
