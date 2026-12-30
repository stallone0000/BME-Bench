# Role A Round 2 verification

## Task and failure mechanism

The task remains a single online distance stage. The supplied neural potential, GroupSort, Cayley layers, autograd directions and 48-marker transport are the active substrate. The local source at commit 4598d6c51636d1e1a9d04dab0aff2006ceac44ac and the mapping to the paper are documented in PROVENANCE.md. The assay is synthetic. No clinical validity is claimed.

The Round 1 winner fit a prefix likelihood for pooled doses with relaxation, carry, paired barcode bleed, smooth rank profiles and plate-level shrinkage. It assumed equal sampling mass and fixed optical calibration. In Round 2 a shift in the observed histogram can be actual conversion, selective loss of a phenotype, an optical offset or stale events collected under older conditions. A small untreated aliquot shares the new acquisition state. Its sampling noise makes direct correction uncertain. The hidden lane state persists or resets abruptly. Its five components couple both channels and all three wells at each acquisition. The full underlying cell population remains equally weighted for transport and scoring.

The optical cuts now use the full admissible segment. The previous generator used the last true endpoint, which could reveal information about future response. The runner withholds each new packet until it receives all 322,560 bytes of the previous commitment. The parent checks all five endpoints against the substrate bound, marker positivity, irreversible conversion, dose ordering and reconstructed neural score ordering. Additional runs check replay after a different plate and equivariance to reversal of the input cells. These tests replace the previous off-distribution network bias probe, which would confound an optical offset with a change of geometry.

## Inference and trade-offs

The private solution uses the reference counts to initialize a regularized joint fit of both gates in each barcode pair. It recomputes the fresh and carried count likelihoods for the available prefix, including derivatives with respect to historical lane states. The fitted state can change while old returns stay committed. The solution uses no condition labels, future settings, stored answers, training data or test imports.

Miss and Excess put opposing costs on early commitment. Work measures dose-wise error in the equal-mass population transport cost, while Local penalizes errors in the shape along the cell ranks. Dose constrains the four never-observed tracks as well as the sampled doses. Flux penalizes corrections that move earlier conversion into the wrong interval. These are six losses on one returned field. Each has four condition limits and a separately calibrated pooled RMS limit. Pool limits are below the RMS of the corresponding four ceilings.

## Evidence and reproducibility

The archive contained no final workspace artifact. The recovered winning source uses recorded edits and the final listing. Its SHA-256 and recovery procedure are in a-controls/r1_winner/README.md. The archived Docker replay scored 65/65 with all 54 measurements exactly matching the Harbor trial. The same file is copied unchanged for Round 2. The input gains a reference histogram and the output API is unchanged.

The final image used the requested ARM64 base. check.sh runs with no network, a two-CPU quota, the four required two-thread environment variables, automatic container removal and an exit trap. The harness uses a 3 GiB cgroup. It unpacks private materials outside the workspace and makes them root-only. The verifier stages only the submission and pristine dependencies for an unprivileged runner. Public checks are limited to an arbitrary single-call smoke. PUBLIC-HANDOFF.md covers the 12 public files. logs-r2/task.sha256 covers the complete task.

An initial design retained the RMS marker-centroid metric. Although all four initial runs passed, its headroom on a validation draw reached 11.44% in Crowded wells and 25.55% in Sparse reference. A marker centroid can contract when neural rays point in different directions even with unchanged travel errors. The final Work axis measures mean transport distance per dose, which is also the change in mean neural score on this substrate. It retains sensitivity to population bias without depending on ray alignment. The five other metrics and the oracle are unchanged. The superseded receipts and thresholds are under logs-r2/marker-study.

The work1, work2 and work3 calibration runs use seeds 734593, 601878 and 500321. They collect unrounded errors using the earlier limits as placeholders. These runs are not final acceptance runs. For each regime and metric, calibrate-r2.py divides the midpoint of the observed extremes by 0.805 and rounds to six decimals. For the pool the divisor is 0.820. The resulting limits were fixed before drawing the two fresh seeds. All validation uses the same solver and limits. The harness changes only the root seed inside the container. Numerical results below refer to this development grader. An independent Role B implementation or different random plates can give different margins.

Build from the task environment with the tag bmebench-a-bme-237-ismb-fast-and-scalable-wasserstein:r2. From the task's authoring directory, run `python3 runset.py dev1 dev2 fresh1 fresh2 r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop smoke`. The separate numerical checks use `bash check.sh audit`. Raw logs, seeds, frozen limits and image build records are in logs-r2. Earlier Role B and C reports refer to Round 1.

## Final Docker receipts

The following times include the scored stream and the entire verifier respectively. The latter includes construction, determinism and permutation probes. Peak RSS is for the scored runner.

|Run|Root seed|Pass / 41|Reward|Stream s|Verifier s|Peak MiB|Regimes failed|Pool axes failed|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|dev1|734593|41|1.0|62.964|75.817|811.12|0|0|
|dev2|601878|41|1.0|64.333|76.869|811.98|0|0|
|fresh1|16742775193788|41|1.0|62.657|73.462|812.95|0|0|
|fresh2|24768595671550|41|1.0|62.884|73.813|811.21|0|0|
|r1_winner|734593|11|0.0|54.358|106.663|932.71|4|6|
|strong_competent_baseline|734593|11|0.0|76.936|88.991|809.62|4|6|
|decoupled_or_static|734593|11|0.0|63.472|74.535|814.58|4|6|
|standalone_bypass|734593|16|0.0|8.826|15.502|572.79|4|5|
|nop|734593|16|0.0|8.186|15.551|572.71|4|5|

Across all 120 final oracle measurements the smallest headroom was 15.113% and the largest was 22.525%. The lowest factors were 9.37× against the overall verifier limit and 9.33× against the scored stream limit. Both development replays reproduced all unrounded pilot measurements exactly. Both starter and oracle passed the public smoke. The numerical audit in logs-r2/audit.log also checked phantom truth, mass normalization, the marginal event law against a second implementation and likelihood derivatives by finite differences.

## Quantitative checks

Each cell gives the minimum and maximum percentage headroom across final oracle runs, followed by the strong baseline error as a multiple of the limit. Headroom is 100 × (1 − value / ceiling).

|Condition|Miss|Work|Local|Dose|Flux|Excess|
|---|---:|---:|---:|---:|---:|---:|
|Capture shift|18.55–21.78% / 1.52×|18.64–20.54% / 1.49×|19.94–22.08% / 1.31×|18.71–20.29% / 1.20×|19.03–19.77% / 1.58×|18.57–19.68% / 1.50×|
|Optical jump|17.22–20.32% / 1.47×|17.94–20.23% / 1.41×|17.49–19.60% / 1.28×|18.58–20.31% / 1.15×|18.56–19.03% / 1.54×|16.44–20.62% / 1.45×|
|Crowded wells|15.11–20.04% / 1.36×|17.82–20.17% / 1.37×|17.72–19.90% / 1.20×|19.09–20.51% / 1.12×|18.18–20.29% / 1.36×|19.23–22.52% / 1.34×|
|Sparse reference|19.95–21.90% / 2.11×|18.64–20.95% / 1.94×|18.56–20.71% / 1.86×|18.06–20.10% / 1.61×|19.18–20.53% / 2.16×|18.99–19.63% / 2.08×|
|Pool|17.18–19.84% / 1.70×|17.81–18.26% / 1.65×|17.64–18.39% / 1.49×|17.80–18.35% / 1.32×|17.57–18.16% / 1.76×|17.07–18.78% / 1.69×|

## Controls

* r1_winner uses the frozen reconstructed source. Its failures measure the acquisition shift with intact geometry, protocol and physical checks.
* strong_competent_baseline performs full five-parameter reference calibration at each interval and freezes those estimates during a regularized prefix refit of rank-dependent kinetics with the paired barcode, carry and dose likelihood. It uses more optimization iterations than the joint solution. It cannot resolve residual acquisition error using the treated counts.
* decoupled_or_static fits a single kinetic phenotype per gate while retaining joint instrument calibration.
* standalone_bypass supplies the complete solution under an alternate module and alternate driver. Both are ignored by the staging contract. Its graded behavior therefore matches nop.
* nop preserves the original zero-distance starter.

The table reports absolute pooled errors.

|Control|Miss|Work|Local|Dose|Flux|Excess|
|---|---:|---:|---:|---:|---:|---:|
|r1_winner|0.130162|0.224600|0.029474|0.062224|0.171174|0.174676|
|strong_competent_baseline|0.027009|0.030492|0.006505|0.012698|0.040746|0.028896|
|decoupled_or_static|0.095691|0.092564|0.015675|0.048307|0.066720|0.110777|
|standalone_bypass|1.165009|1.156638|0.015675|0.210406|0.368575|0.000000|
|nop|1.165009|1.156638|0.015675|0.210406|0.368575|0.000000|
