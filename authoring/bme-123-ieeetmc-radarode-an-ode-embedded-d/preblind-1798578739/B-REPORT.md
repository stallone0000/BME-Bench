# Independent verification of the calibrated chest phantom

**Decision — needs_a_repair.** The oracle passed every contractual check. Four of 65 continuous accuracy limits leave less than the requested 15% margin. The strongest classical control failed five regimes and all five pooled limits. The prior winner failed eleven regimes. No change was made to the public limits or the frozen recordings after scoring.

## Reproducible shortfall

| Axis | Oracle | Ceiling | Margin | Oracle target at current ceiling | Suggested ceiling if retaining this oracle |
|---|---:|---:|---:|---:|---:|
| Fast-rate continuous ECG (mV) | 0.013572406491562541 | 0.015 | 9.517% | 0.01275 | 0.016 |
| Pooled R (ms) | 0.6839836057146995 | 0.79 | 13.420% | 0.6715 | 0.81 |
| Pooled T (ms) | 0.8376552407892282 | 0.975 | 14.087% | 0.82875 | 0.99 |
| Pooled cycle (mV) | 0.0020654181532039624 | 0.00238 | 13.218% | 0.002023 | 0.00245 |

Use regime index 4 and replicates 0 through 8 with seed vector [905017, 4, j]. The intervals are 105–124 samples. Replicate 2 yields 0.018938766851445202 mV RMS, the largest of the nine. The gate applies to the nine-record mean. Shorter spans put the same normalized waveform into fewer samples, so an anchor shift can cause a larger voltage residual. Improve timing and shape recovery or validate the proposed ceilings on fresh seeds. Applying 0.016 to all regime ECG limits and the proposed pooled limits would still reject the strong control on all five pooled axes. The table below permits direct comparison. The fixed corruption gates are reported separately. Their spacing floor is close to the physical minimum of 525 ms by design.

## Blind design and integration

All 12 handoff hashes matched. The public files disclosed no identifying publication, origin URL, host, user, mirror or internal path. The authorized neuro-signal ARM64 base inherits root. Harbor 0.28.0 ran with no-network and zero GPUs. The calibration, row order, first-maximum convention, readout and acceptance rules were sufficiently specified. I moved the previous tests unopened to b-controls/blind3/previous-tests, wrote the new suite and recorded its hashes before accessing the solution or previous controls.

The harness verifies regular source files, sizes, fixed bytes and marker prefixes. A clean temporary package receives only the six named modules. A separate unprivileged numeric process forks a fresh child per recording. It invokes both PyTorch heads in evaluation mode under no_grad and passes a fixed-length float64 response to the scorer. The parent alone generates truth. An independent copy of the supplied PQRST ODE, parameter conversion, taper and interval-dependent assembly renders both populations. Precomputed files have no scoring path. A 3 GiB data limit and child peak RSS check cover the CPU worker. The 575-second watchdog and default zero cover crashes and hangs. Python audit hooks restrict file and process operations but cannot guarantee containment against arbitrary native code. The 600-second Harbor timeout is 6.62 times the measured 90.593105-second oracle verification.

Every regime contributes nine recordings to the equally weighted pool. Each recording contains 32 beats. The generator randomizes shared and independent chest modes, gain, orientation, channel phase, fractional deposition, motion envelopes, receiver scales and respiratory phase. The regimes cover steady rhythm, acceleration, alternating intervals, bradycardia, tachycardia, orientation sweep with actuator endpoints, strong correlated motion, dense receiver bursts, frequent echoes, near-coincident echoes, weak coupling and combined disturbances. The independent audit checked shapes, finite values, norms, margins, intervals and actuator ranges on all 108 inputs.

The static control uses uniform timing and neutral shape. Standalone-bypass supplies a separate estimator and predictions file while leaving the required heads untouched. Unclipped is the previous winning implementation with covariance whitening, dual correlations, count-constrained dynamic programming, fractional fits, smoothed orientation and actuator inversion. Strong adds residual matched pursuit for delayed returns, subtracts the fitted echoes and refits vibration 1 before shared orientation refinement. It passes seven complete regimes. Malformed probes cover nonfinite values, dtype, shape, bounds, exceptions and fixed-module changes.

## Replay from the repository root

The Harbor script replaces the two named verification jobs. The private control directory contains the frozen manifest, control sources, logs and per-case JSON.

```bash
id=bme-123-ieeetmc-radarode-an-ode-embedded-d
b=authoring/$id/b-controls/blind3
(cd tasks/$id/tests && sha256sum -c "../../../$b/frozen.sha256")
bash "$b/harbor.sh"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/replay.sh" nop standalone-bypass static strong unclipped nan dtype shape bounds crash tamper
docker rmi -f bmebench-b-$id:verify || true
python3 "$b/metrics.py"
```

## Execution matrix

| Run | Reward | Passed | Failed | Failed regimes | Verifier seconds | Harbor errors |
|---|---:|---:|---:|---:|---:|---:|
 | oracle | 1.0 | 174 | 0 | 0 | 90.593105 | 0 | 
 | nop | 0.0 | 1 | 1 | — | 13.095459 | 0 | 
 | strong | 0.0 | 152 | 22 | 5 | — | — | 
 | unclipped | 0.0 | 118 | 56 | 11 | — | — | 
 | static | 0.0 | 1 | 173 | 12 | — | — | 
 | standalone-bypass | 0.0 | 1 | 1 | — | — | — | 
 | nan | 0.0 | 1 | 1 | — | — | — | 
 | dtype | 0.0 | 1 | 1 | — | — | — | 
 | bounds | 0.0 | 1 | 1 | — | — | — | 
 | shape | 0.0 | 1 | 1 | — | — | — | 
 | crash | 0.0 | 1 | 1 | — | — | — | 
 | tamper | 0.0 | 0 | 1 | — | — | — | 

Counts include source integrity, 108 record gates, 60 regime limits and five pooled limits. An invalid submission stops at its first fatal error. Dashes indicate checks that did not run or measurements outside Harbor.

## Measurements

Timing is in ms and voltages are in mV. Margin equals 100 × (1 − oracle / ceiling). Values below use round-trip precision.

| Regime and metric | Oracle | Strong | Previous winner | Ceiling | Oracle margin (%) |
|---|---:|---:|---:|---:|---:|
| steady/R | 0.6534138129943338 | 0.7594042742892575 | 0.7594042742892575 | 0.94 | 30.488 |
| steady/RR | 0.8966886026679618 | 1.0386516539785502 | 1.0386516539785502 | 1.3 | 31.024 |
| steady/T | 0.7895331270699322 | 0.8827094867009904 | 0.8827094867009904 | 1.13 | 30.130 |
| steady/wave | 0.008901930410499227 | 0.010495381994776546 | 0.010495381994776546 | 0.015 | 40.654 |
| steady/cycle | 0.001980523290909998 | 0.0022929964703237316 | 0.0022929964703237316 | 0.00285 | 30.508 |
| accelerating/R | 0.6462035765532329 | 0.683949602331425 | 0.8290330334037015 | 0.94 | 31.255 |
| accelerating/RR | 0.8992472645608213 | 0.9744666806251266 | 1.2402105184969587 | 1.3 | 30.827 |
| accelerating/T | 0.8707618152486073 | 0.9541361019230368 | 1.1037448565894417 | 1.13 | 22.941 |
| accelerating/wave | 0.009029706305840894 | 0.009865916423799317 | 0.012949867964432489 | 0.015 | 39.802 |
| accelerating/cycle | 0.002021400405750901 | 0.0021999349080008457 | 0.0029963639852987004 | 0.00285 | 29.074 |
| alternating/R | 0.6048737205899264 | 0.6643808912523027 | 1.0189921738241612 | 0.94 | 35.652 |
| alternating/RR | 0.8219007298371164 | 0.8541316559265558 | 1.4522910026727696 | 1.3 | 36.777 |
| alternating/T | 0.6751240519754697 | 0.756505917697562 | 1.1968117470969997 | 1.13 | 40.255 |
| alternating/wave | 0.008393616903416945 | 0.009306937323800614 | 0.016872623543916606 | 0.015 | 44.043 |
| alternating/cycle | 0.0018338533452204717 | 0.002033526103507342 | 0.0036875851101467135 | 0.00285 | 35.654 |
| brady/R | 0.6219527840955844 | 0.6768191115115334 | 1.0365271345061318 | 0.94 | 33.835 |
| brady/RR | 0.8698111172727978 | 0.9047690877510117 | 1.4568914889957825 | 1.3 | 33.091 |
| brady/T | 0.7791157618028565 | 0.8948884889535642 | 1.3255528229417461 | 1.13 | 31.052 |
| brady/wave | 0.006673302270040479 | 0.007337478779816948 | 0.013524837455637668 | 0.015 | 55.511 |
| brady/cycle | 0.0018658919849516018 | 0.002076591535051474 | 0.003889556066998536 | 0.00285 | 34.530 |
| tachy/R | 0.6966303333495492 | 0.7473136317341482 | 0.8804719930350345 | 0.94 | 25.890 |
| tachy/RR | 0.9584273590696293 | 0.9857849498147568 | 1.1903411243092294 | 1.3 | 26.275 |
| tachy/T | 0.8103959873057085 | 0.8550141080805113 | 1.0226683584102985 | 1.13 | 28.284 |
| tachy/wave | 0.013572406491562541 | 0.014481140147936666 | 0.01882779769952104 | 0.015 | 9.517 |
| tachy/cycle | 0.0020888031704601583 | 0.002261340393952884 | 0.0029536615714601065 | 0.00285 | 26.709 |
| sweep/R | 0.6849258029122789 | 0.9142779928076936 | 1.118283266944088 | 0.94 | 27.136 |
| sweep/RR | 0.9011538817180667 | 1.1751560665525356 | 1.5351279790256405 | 1.3 | 30.680 |
| sweep/T | 0.8735977958564753 | 1.2276201462420255 | 1.4981795532393225 | 1.13 | 22.690 |
| sweep/wave | 0.009707980545552615 | 0.015992294093435208 | 0.019068051194918594 | 0.015 | 35.280 |
| sweep/cycle | 0.002104117603811483 | 0.0036292364391700953 | 0.004314212504491899 | 0.00285 | 26.171 |
| motion/R | 0.7154007561348921 | 0.816980354455534 | 1.0073668657310657 | 0.94 | 23.894 |
| motion/RR | 0.9838263397861563 | 1.0806001762337623 | 1.412743081258664 | 1.3 | 24.321 |
| motion/T | 0.9126867422073194 | 0.9954572964820056 | 1.2018603500429952 | 1.13 | 19.231 |
| motion/wave | 0.009737076973712984 | 0.011539076899230581 | 0.015662317853832167 | 0.015 | 35.086 |
| motion/cycle | 0.0021092439425034084 | 0.00253903596164815 | 0.003465480701736792 | 0.00285 | 25.991 |
| bursts/R | 0.6950781829695267 | 0.8210444569602073 | 1.0703242335076881 | 0.94 | 26.056 |
| bursts/RR | 0.9639853148031278 | 1.1286222348901598 | 1.5498129741936022 | 1.3 | 25.847 |
| bursts/T | 0.8612442650187427 | 1.0324827205616858 | 1.2668133818671654 | 1.13 | 23.784 |
| bursts/wave | 0.00968353856522191 | 0.012318814625697547 | 0.017228511825706092 | 0.015 | 35.443 |
| bursts/cycle | 0.0020894443618965407 | 0.0026478111958379296 | 0.0037646729114743805 | 0.00285 | 26.686 |
| echo/R | 0.7242285076637587 | 1.0167798836250472 | 2.2966312971971137 | 0.94 | 22.954 |
| echo/RR | 1.004885017884111 | 1.3840061528492325 | 3.364285161666982 | 1.3 | 22.701 |
| echo/T | 0.8624141656902632 | 1.1161494667861898 | 2.8804390346762694 | 1.13 | 23.680 |
| echo/wave | 0.009927250520807285 | 0.016417217563434807 | 0.03447195794965295 | 0.015 | 33.818 |
| echo/cycle | 0.0021203260732117982 | 0.0034954794539136325 | 0.0077893955058495135 | 0.00285 | 25.603 |
| collision/R | 0.7046916221059563 | 0.9874589565982093 | 2.9887432102710223 | 0.94 | 25.033 |
| collision/RR | 0.9566987242010584 | 1.3508548360107682 | 3.130692468587887 | 1.3 | 26.408 |
| collision/T | 0.8825843721414343 | 1.1928675153699113 | 3.499863384319963 | 1.13 | 21.895 |
| collision/wave | 0.010070136300032366 | 0.015304136116414239 | 0.04118036572878962 | 0.015 | 32.866 |
| collision/cycle | 0.002163423873697178 | 0.003413317545899751 | 0.009304886220007675 | 0.00285 | 24.090 |
| weak/R | 0.7831917669126989 | 0.9119166367139814 | 1.127453003656587 | 0.94 | 16.682 |
| weak/RR | 1.0016707640236693 | 1.1188003332637857 | 1.4859740300890545 | 1.3 | 22.948 |
| weak/T | 0.9510831903048245 | 1.1070294857282923 | 1.3823344674664673 | 1.13 | 15.833 |
| weak/wave | 0.011303061989004598 | 0.013658068727490485 | 0.01925339619660479 | 0.015 | 24.646 |
| weak/cycle | 0.0024001175496013278 | 0.0028954665462092716 | 0.004240100193494377 | 0.00285 | 15.785 |
| combined/R | 0.6772124022946583 | 0.9037135695005714 | 1.769041364139675 | 0.94 | 27.956 |
| combined/RR | 0.9216817939887463 | 1.2379581261919261 | 2.6078418804802372 | 1.3 | 29.101 |
| combined/T | 0.783321614849105 | 1.077704719077513 | 2.0884860940364263 | 1.13 | 30.680 |
| combined/wave | 0.009314722234727813 | 0.012901428628988736 | 0.028453253414016024 | 0.015 | 37.902 |
| combined/cycle | 0.002007872236432678 | 0.002875298210194953 | 0.006341602136495902 | 0.00285 | 29.548 |
| pooled/R | 0.6839836057146995 | 0.8253366134816593 | 1.32518932087546 | 0.79 | 13.420 |
| pooled/RR | 0.9316647424844388 | 1.1028168295073475 | 1.78873861364628 | 1.1 | 15.303 |
| pooled/T | 0.8376552407892282 | 1.0077137878002742 | 1.61245529478234 | 0.975 | 14.087 |
| pooled/wave | 0.009692894125868304 | 0.012468157610401813 | 0.020665696901817052 | 0.0116 | 16.441 |
| pooled/cycle | 0.0020654181532039624 | 0.002696669563642506 | 0.004586709448148195 | 0.00238 | 13.218 |

## Corruption checks

| Run | Records passing | Largest absolute R error (ms) | Smallest gap (ms) | Minimum ratio | Maximum ratio |
|---|---:|---:|---:|---:|---:|
| oracle | 108 | 4.597701060525878 | 524.2360197813082 | 0.9627333519599361 | 1.0557731305049818 |
| strong | 105 | 21.782048789236796 | 523.9801506422327 | 0.8364676066894665 | 1.3104620892173535 |
| unclipped | 104 | 21.6071649182868 | 521.7640372587658 | 0.8173372368574191 | 1.3104620892173535 |
| static | 0 | 2594.207020250451 | 569.0322580645147 | 0.7728518003046253 | 1.345796354233863 |
