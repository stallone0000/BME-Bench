# Round 1 independent verification

**Ready for C.** The oracle passed all 46 mandatory checks. The strong control missed 13 ceilings, including pooled rate and code error. All six regimes discriminated. The smallest oracle margin was 18.055% on pooled waveform. All 42 oracle metric values matched exactly before and after disabling networking.

## Independence and system boundary

I checked the nine public hashes and reviewed source, metadata, Dockerfile and calibration for provenance. No identifying material was found. The authorized arm64 neuro-signal base inherits root. The only public configuration change was to disable networking explicitly after observing Harbor's public default. I refreshed the handoff digest and repeated both jobs. The verifier itself was frozen before reading the solution. The prior tests were moved unread to b-controls/preexisting-unread. The freeze manifest is b-controls/freeze.sha256.

After freezing I compared upstream forward methods. EmbedLayer, Encoder and Decoder match by Python AST. WeightMapGenerator uses equivalent flattening and omits a redundant squeeze on a dimension of size eight. The benchmark uses the calibrated one-plane gate and hard vector quantizer. The independent parent imports clean copies, recomputes the gain exactly, runs the codec on both submitted and clean drives, and replays the full pressure field. This verifies the mandatory readout path while allowing arbitrary legal estimators in the submission regions.

## Hidden workload

Each family has six independent runs. Each run commits three 300-frame blocks through fixed-size pipes. The unprivileged isolated Python worker gets only the current measurements. New spatial objects reset between runs. The root parent retains truth, checks protected bytes and samples aggregate RSS every 50 ms. The worker budget is 500 seconds with a 580-second outer timeout. Failures default to zero. Checks stop early on invalid inputs or execution errors. The physical model uses updated q before each sample, continuous pressure across blocks, reset camera and drive filters, and all missing times in scoring. Edge flux is checked for conservation before noise.

The seeded generator uses NumPy streams [387115, family index, run index]. It combines frequency drift, asymmetry, modulation, quadratic illumination, local drift, chromatic cross-talk, partial occlusions, quantization and bursts of loss. The sampled initial frequency range is 1.42–1.78 Hz. These engineering phantoms cover a subset of the permitted band and make no clinical claims.

| Family | Distinguishing stress |
|---|---|
| chromatic | Increased reflected-color oscillation with site-dependent leakage |
| persistence | Simultaneously increased varying camera lag and pulse retention |
| footprint | Conservative time-varying mixing up to 0.098 per edge |
| frame_loss | Five four-frame gaps with uninterrupted physical state |
| reflections | Ten nine-frame adjacent-site color mixtures |
| refill | Wider refill distribution and three irregular reloads |

All 108 blocks contribute equally to pooled means. Regime values weight the mean twice and the worst run or epoch mean once, independently per axis. Every check is mandatory. Error limits are compared before rounding. Headroom is 100 × (1 − error / limit).

## Native Harbor 0.28.0 on Docker

| Agent | Trial | Reward | Verify s | Worker interval s | Peak aggregate RSS bytes | Exceptions |
|---|---|---:|---:|---:|---:|---:|
| oracle | bme-120-ieeejbhi-codephys-robust__XUiBq78 | 1.0 | 37.906419 | 34.892344 | 1181351936 | 0 |
| nop | bme-120-ieeejbhi-codephys-robust__dGychwx | 0.0 | 5.856510 | 3.897978 | 1090998272 | 0 |

The 600-second verifier allocation is 15.83 times oracle verification time. Raw trial logs are in synth/b-verify-jobs under the task ID with -oracle and -nop suffixes. Earlier job directories were moved aside before each run.

## Discrimination and fault injection

| Control | Method or rejection | Passed | Failed | Evaluated | Reward |
|---|---|---:|---:|---:|---:|
| nop | Untouched starter | 4 | 42 | 46 | 0.0 |
| bypass | Compiled replacement bench.py rejected by SHA-256 | 0 | 1 | 1 | 0.0 |
| static | Reference-subtracted green with fixed B, L and R | 4 | 42 | 46 | 0.0 |
| strong | Iterative optical and pressure fit with codec search | 33 | 13 | 46 | 0.0 |
| winner | Archived Round 0 winner violated map bounds | 3 | 1 | 4 | 0.0 |
| malformed | NaN logits rejected on block zero | 3 | 1 | 4 | 0.0 |
| crash | Exception on block zero | 3 | 1 | 4 | 0.0 |

The independent strong implementation in b-controls/r1/strong/classical.py inverts the grid Laplacian footprint and camera lag, separates optical density directions, alternates robust spatial regression with tile drift, color and pressure fits, interpolates gaps, inverts pulse retention and scores 128 candidate inputs through the fixed codec. Its local rate surrogate uses a 2048-point spectrum with peak interpolation. The archived strategy was copied from a-controls/r0_winner. Fault injection and the archive are additional to the four required controls.

## Quantitative comparison

| Family | Metric | Oracle | Strong | Ceiling | Oracle headroom | Strong result |
|---|---|---:|---:|---:|---:|---|
| pooled | waveform | 0.1065281518 | 0.1164916174 | 0.13 | 18.055% | pass |
| pooled | slope | 0.2196511152 | 0.2502019068 | 0.281 | 21.832% | pass |
| pooled | rate | 0.0537037037 | 0.0986772487 | 0.07 | 23.280% | fail |
| pooled | codes | 0.0978774668 | 0.1589402090 | 0.124 | 21.067% | fail |
| pooled | map | 0.0191306839 | 0.0455725424 | 0.048 | 60.144% | pass |
| pooled | field | 0.4483143662 | 0.5072325822 | 0.59 | 24.015% | pass |
| chromatic | waveform | 0.1090862324 | 0.1164898066 | 0.1515 | 27.996% | pass |
| chromatic | slope | 0.2416455720 | 0.2735865403 | 0.335 | 27.867% | pass |
| chromatic | rate | 0.0677248677 | 0.1105820106 | 0.0922 | 26.546% | fail |
| chromatic | codes | 0.1032140262 | 0.1451202976 | 0.1444 | 28.522% | fail |
| chromatic | map | 0.0192308194 | 0.0549032875 | 0.0758 | 74.630% | pass |
| chromatic | field | 0.4783918216 | 0.5202354464 | 0.69 | 30.668% | pass |
| persistence | waveform | 0.1089281894 | 0.1138280545 | 0.1515 | 28.100% | pass |
| persistence | slope | 0.2248799578 | 0.2555428452 | 0.335 | 32.872% | pass |
| persistence | rate | 0.0640211640 | 0.0957671958 | 0.0922 | 30.563% | fail |
| persistence | codes | 0.1029575792 | 0.1616107809 | 0.1444 | 28.700% | fail |
| persistence | map | 0.0227259533 | 0.0532027637 | 0.0758 | 70.019% | pass |
| persistence | field | 0.4215456114 | 0.4436222333 | 0.69 | 38.906% | pass |
| footprint | waveform | 0.1082621595 | 0.1136631785 | 0.1515 | 28.540% | pass |
| footprint | slope | 0.2235446516 | 0.2482442019 | 0.335 | 33.270% | pass |
| footprint | rate | 0.0502645503 | 0.1039682540 | 0.0922 | 45.483% | fail |
| footprint | codes | 0.0995783007 | 0.1558893057 | 0.1444 | 31.040% | fail |
| footprint | map | 0.0269628240 | 0.0558194849 | 0.0758 | 64.429% | pass |
| footprint | field | 0.5006933961 | 0.5424352004 | 0.69 | 27.436% | pass |
| frame_loss | waveform | 0.1110803961 | 0.1390391073 | 0.1515 | 26.680% | pass |
| frame_loss | slope | 0.2296165505 | 0.2720346669 | 0.335 | 31.458% | pass |
| frame_loss | rate | 0.0518518519 | 0.1370370370 | 0.0922 | 43.762% | fail |
| frame_loss | codes | 0.1045409227 | 0.2015181086 | 0.1444 | 27.603% | fail |
| frame_loss | map | 0.0229474480 | 0.0597188900 | 0.0758 | 69.726% | pass |
| frame_loss | field | 0.5100504266 | 0.6313524023 | 0.69 | 26.080% | pass |
| reflections | waveform | 0.1100386420 | 0.1195665983 | 0.1515 | 27.367% | pass |
| reflections | slope | 0.2213131870 | 0.2540129521 | 0.335 | 33.936% | pass |
| reflections | rate | 0.0521164021 | 0.0910052910 | 0.0922 | 43.475% | pass |
| reflections | codes | 0.0992462147 | 0.1621679119 | 0.1444 | 31.270% | fail |
| reflections | map | 0.0211570320 | 0.0511748569 | 0.0758 | 72.088% | pass |
| reflections | field | 0.4746890737 | 0.5539564032 | 0.69 | 31.204% | pass |
| refill | waveform | 0.1138872777 | 0.1204407279 | 0.1515 | 24.827% | pass |
| refill | slope | 0.2317204586 | 0.2692958915 | 0.335 | 30.830% | pass |
| refill | rate | 0.0653439153 | 0.1055555556 | 0.0922 | 29.128% | fail |
| refill | codes | 0.1014121743 | 0.1568808879 | 0.1444 | 29.770% | fail |
| refill | map | 0.0217986247 | 0.0455056516 | 0.0758 | 71.242% | pass |
| refill | field | 0.4814344966 | 0.5255437914 | 0.69 | 30.227% | pass |

## Reproduction from repository root

```bash
id=bme-120-ieeejbhi-codephys-robust-video-bas
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash authoring/$id/b-controls/r1/run.sh nop bypass static strong winner malformed crash
docker rmi -f bmebench-b-$id:verify || true
source /data/shared/envs/harbor-bench/bin/activate
for agent in oracle nop; do
  env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$PWD/synth/b-verify-jobs" --job-name "$id-$agent-recheck-$(date +%s)"
done
```
