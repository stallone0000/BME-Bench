# Role B independent verification

## Scope and independence

I read the permitted public files first, verified all 13 handoff digests and found no source citations, links, local identities or infrastructure paths in them. The imaging base is bmebench-base-imaging-gpu:arm64 and starts as UID 0. The task explicitly assigns CPU execution with zero GPUs. The CPU sampler runs the supplied FlowNet, classifier-free guidance and ICPlan after every update. The reconstruction uses paired fan-beam CSR matrices and a view-dependent detector. The contract permits custom solvers. Execution of the trusted prior and agreement with the physical operators are enforced outside the submission.

I archived the prior tests unread and wrote the complete verifier before opening the solution or private controls. The initial freeze and runs are in b-controls/initial. The initial oracle passed but worst projection RMSE 0.010235530145569 against 0.0119 left only 13.99% margin. After unblinding I raised the minimum image spread from 0.09 to 0.135 across the suite, keeping the same random draws, acquisitions and public scoring rules. The intermediate version is in b-controls/calibrated. I then made timeout cleanup ignore repeated termination signals. The final freeze is blind-freeze.sha256. All controls and both native jobs ran again after the last edit.

## Hidden design

Twelve equal-weight pairs use fixed seeds with staggered, jittered angular grids, N of 48 or 56, 38–40 views, 71 or 83 channels and radius from 1.5N to 4N. The phantoms contain heterogeneous tissue, low-attenuation cavities, a dense shell, a small inclusion and changing focal contrast. Each family contributes two scans to each arithmetic mean. All gates are mandatory.

| Family | Stress |
|---|---|
| Wrap | Angles beyond a revolution with varying radius |
| Channel excursions | Shared signed offsets reaching both limits |
| View loss | Locked full views and clustered missing bins |
| Impulses | Frequent signed outliers and higher heteroscedastic noise |
| Drift reversal | Alternating near-limit shifts with clipping |
| Focal change | Strong localized inter-section differences |

The generator asserts per-view and per-channel ordinary coverage and sensitivity using actual noise scales and impulse flags. Only the adapter inputs cross the pipe. Each acquisition case combines four stages of finite, shape, range, mask and lock validation, eight full-grid probes and six individual errors. Six additional cases test the pooled ceilings. One case tests execution and memory. After a fatal adapter error all unevaluated cases fail closed. A separate random inner-product audit over all scans had maximum absolute discrepancy 1.74e-12 or less.

The shell checks trusted digests and copies ordinary source files into a fresh directory. The worker runs as UID 65534 with an isolated interpreter, single-threaded math and no GPU. The parent scores the final prior output. The 3 GiB monitor samples summed container process RSS every 100 ms, which can double count shared pages or miss short peaks. The outer 585 s guard leaves time for cleanup. The timeout control injects SIGTERM into the timeout process during a deliberately stalled worker.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Verifier s | Trial s | Exceptions |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 1.0 | 19 | 0 | 33.390790 | 48.506984 | 0 |
| nop | 0.0 | 0 | 19 | 3.366627 | 16.876220 | 0 |

The 600 s verifier allowance is 17.97 times oracle verification. Peak sampled RSS was 1,010,212,864 bytes. Maximum operator error was 8.881784197e-15 against 1e-7. All twelve oracle metric and probe records matched the preceding native run exactly.

## Discrimination

| Control | Pass | Fail | Reward | Failed acquisition families |
|---|---:|---:|---:|---|
| nop | 0 | 19 | 0.0 | worker stopped |
| standalone-bypass | 1 | 18 | 0.0 | wrap, channel_excursions, view_loss, impulses, drift_reversal, focal_change |
| static | 1 | 18 | 0.0 | wrap, channel_excursions, view_loss, impulses, drift_reversal, focal_change |
| strong | 8 | 11 | 0.0 | wrap, view_loss, impulses, focal_change |
| winner | 6 | 13 | 0.0 | wrap, channel_excursions, view_loss, impulses, focal_change |
| malformed | 0 | 19 | 0.0 | worker stopped |
| timeout | 0 | 19 | 0.0 | worker stopped |

Nop leaves the starter transpose shape incorrect. Standalone returns constant tissue and zero operators. Static solves for tissue with fixed encoder drift and zero offsets. Winner is the unmodified previously passing independent solver. It uses bounded L-BFGS-B, robust noise weighting, separable blur, joint calibration, spatial and section TV and prior feedback. Strong increases its iteration caps to 600/750/900/1100, increases section coupling and reduces final TV smoothing. Both optimizers completed all stages. Malformed emits a NaN. Timeout tests the signal path without waiting 585 seconds.

## RMSE and headroom

Margin is 100 times one minus the ratio of error to ceiling. Worst is the maximum over twelve scans for each method.

| Axis | Scope | Ceiling | Oracle | Strong | Winner | Oracle margin |
|---|---|---:|---:|---:|---:|---:|
| attenuation | pooled | 0.0022 | 0.00144219487682 | 0.00266285239801 | 0.00303097973767 | 34.45% |
| attenuation | worst | 0.0027 | 0.00170298209926 | 0.00343959492605 | 0.003909290015 | 36.93% |
| edge | pooled | 0.0023 | 0.0015228888107 | 0.00271213986565 | 0.00273150313578 | 33.79% |
| edge | worst | 0.0029 | 0.00169191003688 | 0.00338185320968 | 0.00341420342501 | 41.66% |
| change | pooled | 0.00082 | 0.000548551088235 | 0.000820299991063 | 0.000845004530805 | 33.10% |
| change | worst | 0.0011 | 0.000624594706332 | 0.00101521271657 | 0.00102861806624 | 43.22% |
| drift | pooled | 0.00061 | 0.000381565253281 | 0.000477575360963 | 0.000562835618329 | 37.45% |
| drift | worst | 0.00083 | 0.000637934385682 | 0.00066928118926 | 0.000793108858528 | 23.14% |
| stripe | pooled | 0.0185 | 0.0113414959939 | 0.0275487969929 | 0.0434896147214 | 38.69% |
| stripe | worst | 0.036 | 0.0166695716753 | 0.0474458661332 | 0.0727672613463 | 53.70% |
| projection | pooled | 0.01 | 0.00697528173518 | 0.0101363763451 | 0.0100807991931 | 30.25% |
| projection | worst | 0.0119 | 0.00906750491621 | 0.0119643989107 | 0.0118544709894 | 23.80% |

## Reproduction

From the repository root run the authoring directory's b-controls/native.sh with Bash for native jobs. Run b-controls/run.sh with arguments nop standalone-bypass static strong winner malformed and b-controls/interrupt.sh separately. The Docker control runner uses network isolation. Native records are under synth/b-verify-jobs with task ID suffixes -oracle and -nop. No internet access is needed. The public TOML does not explicitly set allow_internet. The grading code makes no network calls.
