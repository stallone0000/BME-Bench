# Role B independent verification

**Return to Role A.** Native Harbor scored the oracle 0.0. Exam 5 exceeded both the attenuation and section maxima. Pooled projection passed with only 11.851% margin. The independent repeat reproduced all 355 case records exactly. The original limits, seeds and test code remain frozen.

## Native Harbor 0.28.0 on ARM64

| Agent | Reward file | Exceptions | Harbor verifier seconds | Inner seconds | Peak sampled bytes | Timeout multiple |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 0.0 | 0 | 61.190418 | 60.546633 | 1837178880 | 9.81× |
| nop | 0.0 | 0 | 15.648696 | 15.201640 | 1035571200 | 38.34× |

Both runs used the main Docker container. Trial receipts and verifier outputs are in b-controls/independent beneath each agent name. Jobs are in synth/b-verify-jobs with task ID plus -oracle or -nop. Previous jobs were moved aside before running. The 600 s timeout clears the fourfold requirement. The public CPU instructions and zero GPU allocation govern despite the imaging-gpu image tag.

## Counterexample and repair targets

Use tests/scans.py exam(5), seed 843727, 64×64, 95 bins, 39 then 31 views per section, h = 0.21, weights (0.14, 0.16), retention (0.63, 0.97). Score the two epochs in order with the original oracle. The terminal post-prior residual peaks at zero-based (section 0, row 41, column 34) in both epochs, +0.020151617260261157 then +0.02022075864820061. This persistent error largely cancels in the temporal difference. The stage 3 latent support misses no tissue above 0.16. See diagnose.py and diagnose.log for the stage trace. Investigate baseline boundary recovery under high persistence and blur, then verify full-grid projection fidelity across the entire panel.

For 15% margin at unchanged ceilings, target worst attenuation ≤ 0.000867, worst section ≤ 0.0006375 and pooled projection ≤ 0.0060775. Recheck all axes after repair. Margin is 100 × (1 − measured / ceiling). Maxima below are taken independently over all 12 exams since each regime has the same ceiling.

| Metric | Statistic | Oracle | Strong | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|
| attenuation | pooled | 0.000799276431445046 | 0.0034491905050745655 | 0.00096 | 16.7420% |
| attenuation | maximum | 0.0011404639632892227 | 0.005712993565688522 | 0.00102 | -11.8102% |
| attenuation | exam 5 | 0.0011404639632892227 | 0.002396603747421805 | 0.00102 | -11.8102% |
| temporal | pooled | 0.00018927043346136086 | 0.0012100397050136377 | 0.00027 | 29.8998% |
| temporal | maximum | 0.00021213289882293987 | 0.0017544738373636588 | 0.000295 | 28.0905% |
| temporal | exam 5 | 0.0002004892544411431 | 0.0010719758891309494 | 0.000295 | 32.0375% |
| section | pooled | 0.0004740823006888703 | 0.0009251028822957447 | 0.00067 | 29.2414% |
| section | maximum | 0.0009293969183566869 | 0.0015076423639446366 | 0.00075 | -23.9196% |
| section | exam 5 | 0.0009293969183566869 | 0.0008341315002138711 | 0.00075 | -23.9196% |
| calibration | pooled | 0.0010971952609285626 | 0.0046441408296547335 | 0.00141 | 22.1847% |
| calibration | maximum | 0.0013187000881455448 | 0.006135354135793173 | 0.001655 | 20.3202% |
| calibration | exam 5 | 0.0011520960528701297 | 0.004493671278992846 | 0.001655 | 30.3869% |
| projection | pooled | 0.00630265349020345 | 0.00815970097442428 | 0.00715 | 11.8510% |
| projection | maximum | 0.006829089408946685 | 0.010306632277953089 | 0.0088 | 22.3967% |
| projection | exam 5 | 0.006829089408946685 | 0.00739459083678197 | 0.0088 | 22.3967% |

## Discrimination

| Run | Passed | Failed | Total | Reward | Failed families |
|---|---:|---:|---:|---:|---|
| oracle | 353 | 2 | 355 | 0.0 | persistence |
| repeat | 353 | 2 | 355 | 0.0 | persistence |
| nop | 98 | 257 | 355 | 0.0 | forward, adjoint, spectrum, persistence, dropout, sparse, pooled |
| standalone-bypass | 98 | 257 | 355 | 0.0 | forward, adjoint, spectrum, persistence, dropout, sparse, pooled |
| static | 290 | 65 | 355 | 0.0 | spectrum, persistence, dropout, sparse, pooled |
| strong | 302 | 53 | 355 | 0.0 | spectrum, persistence, dropout, sparse, pooled |
| r0_winner | 290 | 65 | 355 | 0.0 | spectrum, persistence, dropout, sparse, pooled |
| prior_winner | 290 | 65 | 355 | 0.0 | spectrum, persistence, dropout, sparse, pooled |
| malformed | 1 | 1 | 2 | 0.0 | protocol |

The private controls reuse independently authored B recheck modules. Standalone emits a constant masked field and zero probes. Static performs normalized iterative backprojection with fixed encoder calibration. Strong uses bounded L-BFGS-B with analytic gradients through spectral conversion and causal convolution, robust residuals, joint drift and offset fitting, latent total variation, reference and flat penalties and prior feedback. The unmodified Round 0 winner matches both archived modules byte for byte. The additional prior_winner is the earlier private strategy. Round 0 is the latest competition win identified in the available archive. The NaN control fails immediately when the worker rejects its guidance scalar.

## Independence and coverage

Only public material informed the design. The old tests were moved intact to b-controls/previous.zOVdDh before writing the new tests. The freeze manifest is b-controls/frozen.sha256. Public handoff hashes matched. No source citations, private identifiers, internal paths or mirrors were found in public content. The authorized imaging base inherits root. The supplied FlowNet and ICPlan implement upstream guided inference and velocity conversion. A separate controller loads digest-checked code and weights, calls the sampler 96 times and scores only the committed prior outputs. A submission can implement its own numerical solver as the contract allows. It cannot choose to skip the controller's prior.

Four contract regimes each contain three distinct acquisition conditions. Spectral and fluence variation, high retention, clustered loss of complete views plus scattered dropout, and sparse contrast views combine with clipped drift, saturated signed channel bias, impulse contamination, thin tissue boundaries, focal enhancement and unilateral washout. The generator enforces ordinary coverage and the derivative norm for every unlocked view. The independent matrix and recursive filter audit across 24 epochs found maximum absolute readout disagreement 3.56e−14 or less and dot-product residual below 5.92e−12.

A full run checks one dependency manifest, 96 stage bounds, 96 forward and 96 transpose probes, 60 exam ceilings, five pooled ceilings and one clean exit. Every check is mandatory. The worker receives only the current epoch through binary pipes, runs unprivileged and starts from copied modules. True and submitted histories evolve separately. The monitor samples container RSS at about 100 ms, kills the process group on excess memory or the 585 s cutoff and defaults to zero on failure. The 3 GiB limit is 3221225472 bytes.

## Reproduction

From the benchmark root, run the following in Bash after setting id to the task directory name. The repeat directory contains the installed oracle snapshot. The diagnostic runs the failing examination and a neighboring control. The native runs use the task solution directly.

```bash
id=bme-111-ieeetmi-cross-distribution-diffusi
d=$PWD/authoring/$id/b-controls/independent
t=$PWD/tasks/$id
(cd "$t/tests" && sha256sum -c "$d/../frozen.sha256")
docker build -t bmebench-b-$id:verify "$t/environment"
bash "$d/run.sh" repeat strong r0_winner prior_winner standalone-bypass static malformed
docker run --rm --network none --cpus 2 -v "$d:/d:ro" -v "$t/tests:/tests:ro" bmebench-b-$id:verify python3 /d/diagnose.py
docker rmi -f bmebench-b-$id:verify || true
bash "$d/native.sh"
```

## Regime maxima

Each row reports unrounded worst-case measurements within the indicated three-exam group. The strong baseline passed every operator and protocol check but failed 53 quality checks, including all five pooled metrics.

| Regime | Axis | Oracle | Strong | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|
| spectrum | attenuation | 0.0008192546638341893 | 0.005712993565688522 | 0.00102 | 19.6809% |
| spectrum | temporal | 0.0002042091925474266 | 0.0015768524017963947 | 0.000295 | 30.7765% |
| spectrum | section | 0.0005588352590501528 | 0.0015076423639446366 | 0.00075 | 25.4886% |
| spectrum | calibration | 0.0013107240480742547 | 0.004868876621708824 | 0.001655 | 20.8022% |
| spectrum | projection | 0.006552918228050337 | 0.010306632277953089 | 0.0088 | 25.5350% |
| persistence | attenuation | 0.0011404639632892227 | 0.005638148705254255 | 0.00102 | -11.8102% |
| persistence | temporal | 0.0002004892544411431 | 0.0017544738373636588 | 0.000295 | 32.0375% |
| persistence | section | 0.0009293969183566869 | 0.0009234209727127334 | 0.00075 | -23.9196% |
| persistence | calibration | 0.001261492387917091 | 0.005601223526910863 | 0.001655 | 23.7769% |
| persistence | projection | 0.006829089408946685 | 0.00856828207512416 | 0.0088 | 22.3967% |
| dropout | attenuation | 0.0008038444916309413 | 0.003803492951044253 | 0.00102 | 21.1917% |
| dropout | temporal | 0.00021213289882293987 | 0.0014985405688327418 | 0.000295 | 28.0905% |
| dropout | section | 0.0005613544931722518 | 0.0009655041060844027 | 0.00075 | 25.1527% |
| dropout | calibration | 0.0010983391594232006 | 0.006135354135793173 | 0.001655 | 33.6351% |
| dropout | projection | 0.006542333275608495 | 0.008484339426217331 | 0.0088 | 25.6553% |
| sparse | attenuation | 0.0007666011846714963 | 0.003230354501296943 | 0.00102 | 24.8430% |
| sparse | temporal | 0.00021125087306206894 | 0.0016764331081081 | 0.000295 | 28.3895% |
| sparse | section | 0.0004999575847048578 | 0.0011832116655515112 | 0.00075 | 33.3390% |
| sparse | calibration | 0.0013187000881455448 | 0.004733913129408476 | 0.001655 | 20.3202% |
| sparse | projection | 0.0066701289657186075 | 0.008269272275758462 | 0.0088 | 24.2031% |
