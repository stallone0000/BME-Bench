## Independent verification

The seven public SHA-256 values matched the handoff. Manual review found no identity, citation, URL, host or internal path leaks. The approved neuro-signal ARM64 image has an empty Docker User field and runs as root. This is offline simulated EEG inverse modeling on CPU. The fixed signal path retains the temporal and spatial filtering, dual graph branches and residual fusion from the pinned checkout at f07fce0550c4f69e18fd0138fac91e6a89a00372 and the time and complex FFT loss from utils/FreDF.py. The phantom and atlas are benchmark extensions. No human data or clinical efficacy claims are involved.

The original blind pass preserved the earlier tests under b-original-tests and wrote the independent verifier before opening solution files. It corrected a binary unpacking issue by checking reconstruction on 48 distinct pairs of arrays. The discarded run is under b-controls/invalid-wire.

## Role C timeout repair

The public contract and Harbor both specify 600 seconds for the entire suite. Previously a worker active at second 566 could fail the judge's 565-second deadline, and the shell stopped the judge after 585 seconds. The worker loop now checks only memory. Harbor enforces the whole-suite deadline. A standalone shell fallback sends SIGINT at 600 seconds from judge launch, including imports, generation, both stages and scoring. The three-second kill grace is for cleanup. The launcher initializes failure receipts before running the judge. No time is reserved for scoring by ending either stage early.

The repair changed only tests/judge.py and tests/test.sh in the task. All six hashes were frozen in b-controls/frozen.sha256 before rerunning Harbor. The public files, graph, loss, seeds, generator, worker and ceilings are unchanged. The solution was not opened during repair. The private b-controls/timeout.sh probe checked the live timeout arguments and injected SIGINT during restoration. The worker exited, temporary files disappeared and the fallback JSON and 0.0 reward survived. This exercised signal handling without waiting 600 seconds. Run python3 b-controls/check_receipts.py from this authoring directory to verify the hashes, native results, controls, bounds, regime means and all pooled metrics.

## Coverage and grading

The generator uses NumPy default_rng([830911,j]) with j from 0 to 47. Each consecutive quartet forms a regime. Smooth bilateral phase and excursion drive both the nominal field and the atlas. Spatial Fourier maps supply calibrated derivatives on a jittered cap. Cases include slow and fast cadence, cadence ramps, asymmetry, lateral and anterior drift, intense ocular bursts, persistent electrode faults, spatially clustered missing data, severe packet loss, unequal noise and combined faults. Partial frames can leave just ten measurements. All 1,100 rows count, including boundaries. Offline lookahead is permitted.

Only the two validated modules enter new temporary directories. Separate processes read fresh inputs. The trusted parent computes the nominal field, calls the fixed graph and scores the returned angles with the fixed loss. No workspace predictions enter scoring. The 64 mandatory checks comprise integrity, two execution checks, 48 component-bound checks, 12 regime checks and one pooled check. All gates must pass. Each regime has weight 1/12 and each bout 1/48 in the pooled errors. The worker checks return types, shapes, finiteness and input preservation. A watchdog monitors worker high-water RSS and the cgroup anonymous memory increase against 3 GiB. Sampling may miss brief child-process peaks. No custom syscall filter or runtime read restrictions are used. The shared root container does not provide a security boundary against malicious process manipulation.

Additional probes in b-controls/invalid.sh returned zero for crashes, incorrect shape, float32, NaN and changes outside edit markers. The strong control uses heteroscedastic robust regression, four alternating fits with displacement Jacobians, cubic Savitzky–Golay smoothing, harmonic phase reconciliation and eight graph inversion iterations. Static holds displacement at zero. Standalone bypass retains the fitted signal but treats graph tokens as motor coordinates. Rebuild the prescribed verify image from environment and run bash b-controls/run.sh from the authoring directory to repeat the three nonstarter controls. Native Harbor jobs are under synth/b-verify-jobs with task suffixes -oracle and -nop. No prior round archive was present.

## Native Harbor 0.28.0

The repaired oracle trial zjmRELv verified in 69.153123 seconds and nop trial 926DyYP in 14.798182 seconds. Both had zero exceptions and valid reward files, respectively 1.0 and 0.0. The two jobs share task checksum `675365390bcec549e4175b9da2051f2f22a47354fcb570bce26e8d5782681e5b`. Both results matched their archived pre-repair cases exactly after excluding peak memory readings. The earlier job directories were preserved under the task suffix -pre-repair.FA9FeL. The updated receipt summary is in b-controls/receipts.txt.

Four oracle verifications take 276.612492 seconds against the 600-second budget. Oracle worker peaks were 579288 and 598212 KiB. The smallest headroom among the 65 continuous scoring ceilings was 63.61% on pooled waveform loss. This exceeds the preferred 15–24% range. The separate sample bounds are hard validity checks. Oracle maxima were 1.233214 of 1.6 for coefficients, 4.15 of 5 mm, 66.179724 of 95 degrees and 635.808721 of 700 degrees/s. The last has 9.17% clearance. The repair preserved the public limits and workload. A separate generator sweep found stride rates from 0.508615 to 1.670738 cycles/s, excursions from 0.530602 to 1.224675 and maximum opposition error of 0.451848 radians.

The strong baseline failed asymmetry, contacts, sector loss, heteroscedastic noise and mixed faults. To reproduce the biggest field gap, run the strong control and inspect mixed/0 through mixed/3 (seeds [830911,44] through [830911,47]). Their mean nominal field RMS was 0.8176 µV against 0.100 µV allowed. These bouts combine regional electrode gaps, contact faults and ten-channel frames. The pooled failures were field fidelity, angular velocity and waveform loss.

## Results

| Submission | Pass | Fail | Regimes failed | Pooled axes failed | Reward |
|---|---:|---:|---:|---:|---:|
| oracle | 64 | 0 | 0 | 0 | 1.0 |
| nop | 51 | 13 | 12 | 5 | 0.0 |
| standalone-bypass | 45 | 19 | 12 | 4 | 0.0 |
| static | 51 | 13 | 12 | 5 | 0.0 |
| strong-competent-baseline | 58 | 6 | 5 | 3 | 0.0 |

Headroom is 100 × (ceiling − oracle) / ceiling. Negative values indicate violations. The five axes are displacement, motor field, angle, angular velocity and excess waveform loss.

| Regime | Axis | Oracle | Strong | Ceiling | Headroom |
|---|---|---:|---:|---:|---:|
| slow | mm | 0.09857029573332508 | 0.20614382785673857 | 0.507 | 80.56% |
| slow | uV | 0.024449852045428704 | 0.06587744591566214 | 0.1 | 75.55% |
| slow | deg | 0.053569706812877156 | 0.13458183545030633 | 0.37 | 85.52% |
| slow | deg_s | 0.7084829123660203 | 4.366499166993044 | 6.65 | 89.35% |
| slow | waveform | 1.2468312680721283 | 2.3353798389434814 | 4.25 | 70.66% |
| sprint | mm | 0.08197920967874056 | 0.1781463642008867 | 0.507 | 83.83% |
| sprint | uV | 0.024088768325219802 | 0.060529999835040836 | 0.1 | 75.91% |
| sprint | deg | 0.052532671226426714 | 0.1284847336311904 | 0.37 | 85.80% |
| sprint | deg_s | 1.1491801711635317 | 4.7213935416950035 | 6.65 | 82.72% |
| sprint | waveform | 1.2920588254928589 | 2.3870675563812256 | 4.25 | 69.60% |
| ramp | mm | 0.08855777508229233 | 0.20378648455798978 | 0.507 | 82.53% |
| ramp | uV | 0.024352534971479815 | 0.08320433655710359 | 0.1 | 75.65% |
| ramp | deg | 0.05460201268758988 | 0.15099851176921367 | 0.37 | 85.24% |
| ramp | deg_s | 0.9774684946168404 | 5.117578824686171 | 6.65 | 85.30% |
| ramp | waveform | 1.2898967266082764 | 2.645220696926117 | 4.25 | 69.65% |
| asymmetry | mm | 0.09207536966656212 | 0.24701035699570226 | 0.507 | 81.84% |
| asymmetry | uV | 0.023889920092279006 | 0.2819652271973967 | 0.1 | 76.11% |
| asymmetry | deg | 0.050866028230734876 | 0.3100246437749224 | 0.37 | 86.25% |
| asymmetry | deg_s | 0.8816488745086581 | 9.864910339326856 | 6.65 | 86.74% |
| asymmetry | waveform | 1.2568673491477966 | 7.347796738147736 | 4.25 | 70.43% |
| lateral | mm | 0.08632211417954835 | 0.20744442016575884 | 0.507 | 82.97% |
| lateral | uV | 0.023513803490797812 | 0.06427407765544808 | 0.1 | 76.49% |
| lateral | deg | 0.05161548621021673 | 0.13594757286362402 | 0.37 | 86.05% |
| lateral | deg_s | 0.8732086132229198 | 4.541846063183264 | 6.65 | 86.87% |
| lateral | waveform | 1.2475042343139648 | 2.3896729350090027 | 4.25 | 70.65% |
| fore_aft | mm | 0.08984313516671348 | 0.2220933809768335 | 0.507 | 82.28% |
| fore_aft | uV | 0.023544501397295983 | 0.07494087095497604 | 0.1 | 76.46% |
| fore_aft | deg | 0.05159947055631942 | 0.14448413822889555 | 0.37 | 86.05% |
| fore_aft | deg_s | 0.8371922395737763 | 4.508672978097071 | 6.65 | 87.41% |
| fore_aft | waveform | 1.2610657215118408 | 2.491538882255554 | 4.25 | 70.33% |
| ocular | mm | 0.08783897549911002 | 0.20462889302520476 | 0.507 | 82.67% |
| ocular | uV | 0.024940828207135737 | 0.07521768607170004 | 0.1 | 75.06% |
| ocular | deg | 0.05412284214329253 | 0.1434494504231591 | 0.37 | 85.37% |
| ocular | deg_s | 0.997406347668577 | 5.0288908261596905 | 6.65 | 85.00% |
| ocular | waveform | 1.2769081592559814 | 2.522565543651581 | 4.25 | 69.96% |
| contacts | mm | 0.0824763248889173 | 0.24805858088206106 | 0.507 | 83.73% |
| contacts | uV | 0.023821051500642662 | 0.478403488167058 | 0.1 | 76.18% |
| contacts | deg | 0.04976311033337835 | 0.3753794434852182 | 0.37 | 86.55% |
| contacts | deg_s | 0.9306039677345708 | 14.938941455351463 | 6.65 | 86.01% |
| contacts | waveform | 1.2982637882232666 | 9.688546419143677 | 4.25 | 69.45% |
| sector_loss | mm | 0.10244200637541764 | 0.3606092852303764 | 0.507 | 79.79% |
| sector_loss | uV | 0.02848055218452053 | 0.5042887164273288 | 0.1 | 71.52% |
| sector_loss | deg | 0.05860661219513063 | 0.5939578098902866 | 0.37 | 84.16% |
| sector_loss | deg_s | 0.9073036979603263 | 16.07571416966885 | 6.65 | 86.36% |
| sector_loss | waveform | 1.2970158159732819 | 14.322718799114227 | 4.25 | 69.48% |
| packet_loss | mm | 0.09925084798391212 | 0.274599847608177 | 0.507 | 80.42% |
| packet_loss | uV | 0.025755790825699548 | 0.08411467519190996 | 0.1 | 74.24% |
| packet_loss | deg | 0.057875112837291506 | 0.1632017827798376 | 0.37 | 84.36% |
| packet_loss | deg_s | 1.0715872705222889 | 5.198659508747062 | 6.65 | 83.89% |
| packet_loss | waveform | 1.3961629569530487 | 2.7147827744483948 | 4.25 | 67.15% |
| heteroscedastic | mm | 0.10259181581329947 | 0.3202027504572427 | 0.507 | 79.76% |
| heteroscedastic | uV | 0.02922207371182551 | 0.10053215547079133 | 0.1 | 70.78% |
| heteroscedastic | deg | 0.0643581025792771 | 0.20023533731988802 | 0.37 | 82.61% |
| heteroscedastic | deg_s | 1.1242133140467114 | 6.475224747544374 | 6.65 | 83.09% |
| heteroscedastic | waveform | 1.3810996115207672 | 3.1938359141349792 | 4.25 | 67.50% |
| mixed | mm | 0.0875695630456572 | 0.4519790188941659 | 0.507 | 82.73% |
| mixed | uV | 0.027120579573206106 | 0.8176217163803587 | 0.1 | 72.88% |
| mixed | deg | 0.061266958871090405 | 0.8655205927999268 | 0.37 | 83.44% |
| mixed | deg_s | 1.041922714044524 | 20.805159496443217 | 6.65 | 84.33% |
| mixed | waveform | 1.3453075289726257 | 20.562981605529785 | 4.25 | 68.35% |
| pooled | mm | 0.09162645275945798 | 0.26039193423759477 | 0.4 | 77.09% |
| pooled | uV | 0.025265021360460934 | 0.22424753298539787 | 0.0785 | 67.82% |
| pooled | deg | 0.05506484289030211 | 0.2788554877013724 | 0.298 | 81.52% |
| pooled | deg_s | 0.9583515514523954 | 8.470290926491337 | 5.34 | 82.05% |
| pooled | waveform | 1.2990818321704865 | 6.050175641973813 | 3.57 | 63.61% |

## Sensitivity check

A second version of control 4 subtracts a 1.1 Hz carrier before phase unwrapping and restores it afterward. Run b-controls/demod.sh after building the same image. This improved the score to 60 passes and four failures, still reward 0.0. Sector loss, heteroscedastic noise, mixed faults and the pooled check failed. Pooled field RMS was 0.09140154968857254 µV against 0.0785. Mixed velocity RMS was 8.209242297170508 °/s against 6.65 and waveform error was 4.282850623130798 against 4.25. This variant is counted with the strong control.
