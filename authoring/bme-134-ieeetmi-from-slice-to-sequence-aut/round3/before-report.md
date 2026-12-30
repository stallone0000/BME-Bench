# Role A repair verification

## What changed

Both original B submissions scored 1.0 again on the unchanged suite. The archived workload is in revision/old/tests. A taper decision resolves the particular serial pair, so serial tracking alone was insufficient. This repair preserves those adjacent slabs and couples the online decision to image quality and measurement consistency across the entire volume.

The 12 cohorts cover reference acquisition, fine and thick sampling, objects reaching field ends, repeated detections, abrupt motion, obliquity, oblique streaks, low enhancement, lateral contact, serial nodes and broad blur. Each has eight independently seeded volumes with six nodes and a long tubular mimic. Additive line offsets and oscillatory bands vary across planes, superposed on correlated texture, soft-tissue gradients and noise. Pixel values use the blurred continuous ellipsoidal cross section. Hidden annotations use projected unblurred extents. Every volume requires whole-identity matching across z. The two directional area losses prevent compensating undersizing with expansion. Center, diameter and boundary change measure different aspects of subpixel accuracy.

## Inference and integrity

The source mapping is in PROVENANCE.md. The ARM64 imaging base runs the extracted CPU decoder with torch multihead attention, asymmetric visibility, top-k gather, residual box transform, projected similarity and autoregressive query feedback. The upstream single-direction loop owns the live paths. It executes the submitted heads every slice and finalizes each provisional identity in birth order. The worker validates protected bytes, bindings, callback counts, input preservation, finite shapes, track geometry and correction limits. The grader keeps truth separate and rejects overlapping duplicates. These Python checks do not provide a security sandbox against a hostile root process.

The oracle estimates row and column offsets from the image, excludes strong enhancement and fits a rotated soft edge with local background and confidence. Online competition uses observed taper, motion and affinity. Longer untapered histories can span the scan as motion references. The final fit separates common displacement from each oblique line and estimates section scale and phase without changing support or identity. No model training, imported weights or GPU slot is needed. The accuracy numbers apply to controlled phantoms only.

## Docker evidence

The final image was built from environment with the specified dev tag. Each run used a new container with automatic removal, networking disabled, two CPUs and a 3 GiB limit. The public smoke passed before and after installation. The independent audit accepted all 96 perfect predictions within 1e-10 and rejected 384 malformed outputs covering singleton, duplicate, nonfinite and out-of-field boxes.

Development uses seed base 1864209. A separate pilot used 4918837. The first independent set uses 8530221. After tightening the regime boundary-change ceiling from 0.059 to 0.0585 mm, a further unseen holdout used 6239017. Each base adds 101 times the regime index and the within-regime volume index. On that holdout defocus missed area reached 0.022288 against 0.026, leaving only 14.28%. The final oracle reduces systematic undersizing by changing the common diameter multiplier from 0.9985 to 0.9988 while keeping the limits fixed. The next blind draw used 3910571. Its worst missed-area margin was 14.44%. The published per-regime missed ceiling moved from 0.026 to 0.0263 and the pooled excess ceiling from 0.0087 to 0.00875. The development and 3910571 suites ran twice again, as did a new untouched seed base 9472351 after both limits were fixed. Only the seed base varies in the imaging model. For the earlier 8530221 and 6239017 runs and the controls, revision/regrade.py reapplied the final Docker grader to the original per-volume sums and denominators. It checked exact equality of all metric values. Their final records are in revision/scored, with timings from the original Docker runs. The two limits do not enter inference. No seed filtering or case removal was used. Two repeats per reported suite agree exactly on cases, sums, counts, family metrics and reward.

| Run | Checks passed | Reward | Docker wall s | Inference s | Worker peak KiB | Container peak bytes |
|---|---:|---:|---:|---:|---:|---:|
| final-dev3 | 97/97 | 1.0 | 18.022 | 13.849 | 566468 | 499695616 |
| final-dev4 | 97/97 | 1.0 | 11.697 | 8.146 | 575928 | 498962432 |
| check-fresh1 | 97/97 | 1.0 | 20.732 | 16.726 | 565832 | 498786304 |
| check-fresh2 | 97/97 | 1.0 | 12.918 | 9.322 | 591792 | 498851840 |
| check-holdout1 | 97/97 | 1.0 | 13.640 | 10.038 | 566812 | 499642368 |
| check-holdout2 | 97/97 | 1.0 | 14.584 | 11.797 | 571288 | 499048448 |
| check-locked1 | 97/97 | 1.0 | 17.438 | 12.218 | 573852 | 500056064 |
| check-locked2 | 97/97 | 1.0 | 12.482 | 10.110 | 567060 | 500293632 |
| check-unseen1 | 97/97 | 1.0 | 13.103 | 9.928 | 572692 | 498610176 |
| check-unseen2 | 97/97 | 1.0 | 15.741 | 12.591 | 571716 | 498184192 |

The 600 s verifier and 480 s inference deadlines each exceed four times the corresponding maximum. Headroom is 100 × (1 − observed / limit). Each regime row below uses the highest loss for that metric among the twelve cohorts. Raw per-regime values are retained in revision/logs. Discrete rates use the truth count, with 48 objects per regime and 576 pooled. All hard geometry checks passed. Across these five suites the pooled continuous margins range from 16.06% to 21.78%. The minimum regime margin is 15.415%. On the untouched 9472351 suite the worst missed-area margin is 24.59%, slightly above the target band for that secondary guard. All five pooled limits remain binding. These observations do not guarantee the same margins for arbitrary new phantom distributions.

| Suite | Scope | Loss | Value | Limit | Headroom % |
|---|---|---|---:|---:|---:|
| development | pooled | missed | 0.012868886 | 0.0163 | 21.050 |
| development | pooled | excess | 0.007137393 | 0.00875 | 18.430 |
| development | pooled | center | 0.029531370 | 0.0365 | 19.092 |
| development | pooled | diameter | 0.047776807 | 0.0595 | 19.703 |
| development | pooled | change | 0.031996595 | 0.04 | 20.009 |
| development | pooled | misses | 0.000000000 | 0.05 | 100.000 |
| development | pooled | fp | 0.000000000 | 0.05 | 100.000 |
| development | defocus | missed | 0.021452244 | 0.0263 | 18.433 |
| development | streak | excess | 0.011611072 | 0.0146 | 20.472 |
| development | streak | center | 0.046385342 | 0.059 | 21.381 |
| development | defocus | diameter | 0.070661400 | 0.089 | 20.605 |
| development | defocus | change | 0.044478492 | 0.0585 | 23.968 |
| development | worst | misses | 0.000000000 | 0.05 | 100.000 |
| development | worst | fp | 0.000000000 | 0.05 | 100.000 |
| check-fresh | pooled | missed | 0.012750565 | 0.0163 | 21.776 |
| check-fresh | pooled | excess | 0.006956372 | 0.00875 | 20.499 |
| check-fresh | pooled | center | 0.029171399 | 0.0365 | 20.078 |
| check-fresh | pooled | diameter | 0.046824686 | 0.0595 | 21.303 |
| check-fresh | pooled | change | 0.031937280 | 0.04 | 20.157 |
| check-fresh | pooled | misses | 0.000000000 | 0.05 | 100.000 |
| check-fresh | pooled | fp | 0.000000000 | 0.05 | 100.000 |
| check-fresh | defocus | missed | 0.019958048 | 0.0263 | 24.114 |
| check-fresh | streak | excess | 0.011467146 | 0.0146 | 21.458 |
| check-fresh | streak | center | 0.047599511 | 0.059 | 19.323 |
| check-fresh | defocus | diameter | 0.072641598 | 0.089 | 18.380 |
| check-fresh | defocus | change | 0.047999003 | 0.0585 | 17.950 |
| check-fresh | worst | misses | 0.000000000 | 0.05 | 100.000 |
| check-fresh | worst | fp | 0.000000000 | 0.05 | 100.000 |
| check-holdout | pooled | missed | 0.013137582 | 0.0163 | 19.401 |
| check-holdout | pooled | excess | 0.006880832 | 0.00875 | 21.362 |
| check-holdout | pooled | center | 0.029289503 | 0.0365 | 19.755 |
| check-holdout | pooled | diameter | 0.046911963 | 0.0595 | 21.156 |
| check-holdout | pooled | change | 0.032230732 | 0.04 | 19.423 |
| check-holdout | pooled | misses | 0.000000000 | 0.05 | 100.000 |
| check-holdout | pooled | fp | 0.000000000 | 0.05 | 100.000 |
| check-holdout | defocus | missed | 0.021923001 | 0.0263 | 16.643 |
| check-holdout | streak | excess | 0.011930362 | 0.0146 | 18.285 |
| check-holdout | streak | center | 0.046602010 | 0.059 | 21.014 |
| check-holdout | defocus | diameter | 0.074095464 | 0.089 | 16.747 |
| check-holdout | streak | change | 0.048441143 | 0.0585 | 17.195 |
| check-holdout | worst | misses | 0.000000000 | 0.05 | 100.000 |
| check-holdout | worst | fp | 0.000000000 | 0.05 | 100.000 |
| check-locked | pooled | missed | 0.013110438 | 0.0163 | 19.568 |
| check-locked | pooled | excess | 0.006968403 | 0.00875 | 20.361 |
| check-locked | pooled | center | 0.029312760 | 0.0365 | 19.691 |
| check-locked | pooled | diameter | 0.047812936 | 0.0595 | 19.642 |
| check-locked | pooled | change | 0.032046226 | 0.04 | 19.884 |
| check-locked | pooled | misses | 0.000000000 | 0.05 | 100.000 |
| check-locked | pooled | fp | 0.000000000 | 0.05 | 100.000 |
| check-locked | defocus | missed | 0.022245896 | 0.0263 | 15.415 |
| check-locked | streak | excess | 0.011179528 | 0.0146 | 23.428 |
| check-locked | defocus | center | 0.046773619 | 0.059 | 20.723 |
| check-locked | defocus | diameter | 0.074444382 | 0.089 | 16.355 |
| check-locked | defocus | change | 0.045395722 | 0.0585 | 22.400 |
| check-locked | worst | misses | 0.000000000 | 0.05 | 100.000 |
| check-locked | worst | fp | 0.000000000 | 0.05 | 100.000 |
| check-unseen | pooled | missed | 0.012771977 | 0.0163 | 21.644 |
| check-unseen | pooled | excess | 0.007344767 | 0.00875 | 16.060 |
| check-unseen | pooled | center | 0.029566951 | 0.0365 | 18.995 |
| check-unseen | pooled | diameter | 0.048170731 | 0.0595 | 19.041 |
| check-unseen | pooled | change | 0.032347210 | 0.04 | 19.132 |
| check-unseen | pooled | misses | 0.000000000 | 0.05 | 100.000 |
| check-unseen | pooled | fp | 0.000000000 | 0.05 | 100.000 |
| check-unseen | defocus | missed | 0.019832987 | 0.0263 | 24.589 |
| check-unseen | streak | excess | 0.012179202 | 0.0146 | 16.581 |
| check-unseen | streak | center | 0.046383843 | 0.059 | 21.383 |
| check-unseen | defocus | diameter | 0.072706281 | 0.089 | 18.308 |
| check-unseen | streak | change | 0.046056507 | 0.0585 | 21.271 |
| check-unseen | worst | misses | 0.000000000 | 0.05 | 100.000 |
| check-unseen | worst | fp | 0.000000000 | 0.05 | 100.000 |

## Control replays

The competent, measured and previous files match B’s competent, prior-winning and previous modules byte for byte. Corrected taper adds the oracle band correction to B’s classical solver. The check-measured control replaces only the final trajectory estimate with raw centers in the revised oracle. Static uses proposal suppression and Hungarian IoU linking. The standalone component detector leaves the protected driver untouched and cannot supply answers. Nop leaves both heads unchanged.

| Control | Reward | Passed | Failed | Failed regimes | Pooled failures |
|---|---:|---:|---:|---:|---|
| nop | 0.0 | 0 | 97 | 12 | missed, excess, center, diameter, change, misses |
| standalone_bypass | 0.0 | 0 | 97 | 12 | missed, excess, center, diameter, change, misses |
| decoupled_or_static | 0.0 | 0 | 97 | 12 | missed, excess, center, diameter, change, fp |
| strong_competent_baseline | 0.0 | 0 | 97 | 12 | missed, excess, center, diameter, change |
| measured | 0.0 | 0 | 97 | 12 | missed, excess, center, diameter, change |
| previous | 0.0 | 0 | 97 | 12 | missed, excess, center, diameter, change |
| corrected_taper | 0.0 | 64 | 33 | 4 | missed, excess, center, diameter, change |
| check-measured | 0.0 | 80 | 17 | 2 | center, change |

An incomplete pool means a structural failure prevented aggregation. Empty denominators fail. Quantitative replays below all produced usable predictions.

| Control | Missed | Excess | Center | Diameter | Change | Miss rate | FP rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| strong_competent_baseline | 0.072682606 | 0.079099919 | 0.223729856 | 0.381424722 | 0.328079726 | 0.000000000 | 0.000000000 |
| measured | 0.050019458 | 0.054852320 | 0.190666209 | 0.205262229 | 0.190987360 | 0.000000000 | 0.000000000 |
| previous | 0.042995159 | 0.047897362 | 0.148245405 | 0.205262229 | 0.137245351 | 0.000000000 | 0.000000000 |
| corrected_taper | 0.018537029 | 0.011626319 | 0.044974823 | 0.068328265 | 0.058484695 | 0.000000000 | 0.000000000 |
| check-measured | 0.014448635 | 0.008726930 | 0.040983749 | 0.047776807 | 0.043711569 | 0.000000000 | 0.000000000 |

## Replay

From this authoring directory, build the prescribed image and use revision/run with a control directory name or oracle, a new log name and optionally an absolute test directory. For example

```bash
id=$(basename "$PWD")
docker build -t "bmebench-a-$id:dev" "../../tasks/$id/environment"
revision/run oracle repeat-dev
revision/run oracle repeat-fresh "$PWD/revision/fresh"
revision/run oracle repeat-holdout "$PWD/revision/holdout"
revision/run oracle repeat-blind "$PWD/revision/locked"
revision/run oracle repeat-unseen "$PWD/revision/unseen"
revision/run strong_competent_baseline repeat-competent
docker rmi -f "bmebench-a-$id:dev"
```
