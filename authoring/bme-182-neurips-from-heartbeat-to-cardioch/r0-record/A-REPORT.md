# Round 0 engineering report

## Scope and execution

This is an offline inverse problem for a synthetic ventricular calibration rig. It targets the multiscale ECG conditioning mechanism isolated by the manuscript's encoder ablations. The real source and the differences from the trained generator are documented in PROVENANCE.md. CPU suffices. The image uses the authorized ARM64 physics and robotics base with no installation, CUDA reservation or compose override.

The two independently loaded submission interfaces communicate via physical lead estimates and uncertainty arrays. The verifier reconstructs a complete trajectory in a separate process using the fixed calibration. It checks the immutable prefix and the geometry module by digest. Both clean and recovered voltages enter the extracted reference-relative delay operator and dyadic phase embedding. Their outputs affect shortening, timing, torsion, the projected measurements, and the geometry score. The syntax trees of both original methods and their vendored counterparts match after removal of docstrings (prove.py). In an independent 48-beat ablation with the true state fixed, zeroing the phase features changed ideal tag readings by 0.7062 mm RMS and produced 0.6831 mm position, 5.2567 mm/s velocity and 0.02305 relative area error (coupling.py, results/coupling). A separate standalone estimator generated a valid array in its own test but could not supply either required workspace interface.

The oracle jointly fits fractional shifts, log gains and baseline coefficients in colored voltage noise. It propagates local uncertainty into a temporally correlated spatial model. Its block solve includes the full cross-field prior, a local deformation Jacobian and track offsets eliminated per track. It re-evaluates the actual electrical conditioning during refinement. It scores suspected contact faults using all four measurements together after subtracting that contact's contribution to the current information matrix. Prediction uses no hidden labels, case identity or seed.

Each suite covers 12 regimes, four independent 48-beat series per regime, 2,304 beats, 16,588,800 voltage samples before missingness, 147,456 projected displacements, and 22,118,400 vertex positions. Regimes combine different signal color, timing, disruptions of interbeat continuity, lead outages, electrode faults, shape, projection bias and tracking noise. R1 is colored interference, R2 loss of II, R3 anterior dropout, R4 augmented limb loss, R5 rapid decorrelation with high fault burden, R6 limb dropout with tracking scatter, R7 strongly correlated noise and two absent chest channels, R8 high track bias, R9 reference plus lateral loss, R10 a large chamber with limb loss, R11 low-color noise with V2 absent, and R12 early repolarization with frequent faults. These are controlled perturbations, with no clinical claims.

## Reproducibility

The final verifier used the development seed 38916527. A separate pilot seed 70682476 was used for calibration. With the oracle frozen, a first independent suite used seed 17246709980191. Its 24.63% worst-voltage headroom led to tightening that single regime cap from 0.00795 to 0.0078 mV. No solver or data changes followed. Both suites were rerun and a further untouched confirmation suite was drawn after this change with seed 110214669569921. Each run used a clean docker run --rm container from bmebench-a-bme-182-neurips-from-heartbeat-to-cardioch:dev, two CPUs, 3 GiB including swap, disabled networking and no GPU. The private verify wrapper copies the tests and changes only the seed for independent evaluation. Times cover the scoring program, imports inside main, child startup and scoring. Memory is cgroup memory.peak. Repeat hashes cover all regime, pooled and safety values in printed order. The timeout factor uses the 600 second Harbor limit.

| Run | Reward | Seconds | Timeout factor | Peak GiB | Result SHA-256 |
|---|---:|---:|---:|---:|---|
| dev1 | 1.0 | 59.878 | 10.02× | 1.180 | da8926c3c9ed26db438e1a872bfddd73bde900c5c3eee6911ae83f25688b0864 |
| dev2 | 1.0 | 53.176 | 11.28× | 1.182 | da8926c3c9ed26db438e1a872bfddd73bde900c5c3eee6911ae83f25688b0864 |
| fresh1 | 1.0 | 61.841 | 9.70× | 1.183 | 29a918255a87938f8977aeeab14e3a1ea28e9ce293d70b65f3cd0ee1fe573db2 |
| fresh2 | 1.0 | 46.097 | 13.02× | 1.180 | 29a918255a87938f8977aeeab14e3a1ea28e9ce293d70b65f3cd0ee1fe573db2 |
| confirm1 | 1.0 | 56.326 | 10.65× | 1.176 | 08efae3c428026ae27163149000847e520ee02578e4e87fddfe55ddb871438aa |
| confirm2 | 1.0 | 49.157 | 12.21× | 1.176 | 08efae3c428026ae27163149000847e520ee02578e4e87fddfe55ddb871438aa |

## Calibration

Headroom is 100 times (ceiling minus measured error) divided by ceiling. Regime rows use the worst regime independently for each axis. All scores are errors, lower is better.

| Lock | Metric | Ceiling | Dev | Headroom | First independent | Headroom | Confirmation | Headroom |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| avg | V (mV) | 0.0061 | 0.0049313034 | 19.16% | 0.0048393335 | 20.67% | 0.0049606306 | 18.68% |
| avg | Q (ms) | 0.405 | 0.32477222 | 19.81% | 0.32548886 | 19.63% | 0.32972243 | 18.59% |
| avg | T (ms) | 2.215 | 1.7826634 | 19.52% | 1.7730533 | 19.95% | 1.7765614 | 19.79% |
| avg | X (mm) | 0.252 | 0.20447385 | 18.86% | 0.20359306 | 19.21% | 0.20627711 | 18.14% |
| avg | U (mm/s) | 1.168 | 0.94471889 | 19.12% | 0.93761404 | 19.72% | 0.94847197 | 18.80% |
| avg | A (ratio) | 0.00938 | 0.007597589 | 19.00% | 0.0076245878 | 18.71% | 0.0076898543 | 18.02% |
| worst | V (mV) | 0.0078 | 0.0064566706 | 17.22% | 0.0059919279 | 23.18% | 0.006137892 | 21.31% |
| worst | Q (ms) | 0.511 | 0.40084218 | 21.56% | 0.40409033 | 20.92% | 0.41501529 | 18.78% |
| worst | T (ms) | 2.84 | 2.3681573 | 16.61% | 2.2098547 | 22.19% | 2.2069846 | 22.29% |
| worst | X (mm) | 0.282 | 0.23527217 | 16.57% | 0.2253008 | 20.11% | 0.22100867 | 21.63% |
| worst | U (mm/s) | 1.29 | 1.0404982 | 19.34% | 1.0039465 | 22.17% | 1.0216255 | 20.80% |
| worst | A (ratio) | 0.01055 | 0.0085484303 | 18.97% | 0.0085406841 | 19.05% | 0.0084029513 | 20.35% |

| Hard check | Bound | Dev | First independent | Confirmation |
|---|---:|---:|---:|---:|
| Two stage array contracts and intact calibration | all | pass | pass | pass |
| Finite values, positive scales and coefficient magnitudes ≤ 6 | zero violations | 0 | 0 | 0 |
| Smallest oriented dot product (mm⁴) | > 0 | 370.4926 | 417.06836 | 329.94299 |
| Largest step (mm) | 3.5 | 2.7148212 (22.43%) | 2.676424 (23.53%) | 2.8648272 (18.15%) |
| Largest excursion (mm) | 24 | 19.275638 (19.68%) | 19.751945 (17.70%) | 20.092818 (16.28%) |

## Regime-level oracle evidence

Numbers are arithmetic means of per-beat RMS errors in the units above.

| Suite | Regime | V | Q | T | X | U | A |
|---|---:|---:|---:|---:|---:|---:|---:|
| dev1 | 1 | 0.0053507434 | 0.33573549 | 2.1045978 | 0.21107078 | 1.0047566 | 0.0081537037 |
| dev1 | 2 | 0.004248429 | 0.31006097 | 1.5535978 | 0.21059727 | 0.97584371 | 0.0069906526 |
| dev1 | 3 | 0.0058494038 | 0.35898339 | 1.9349351 | 0.18415836 | 0.85948773 | 0.0075286057 |
| dev1 | 4 | 0.0039867862 | 0.23835569 | 1.5793377 | 0.23527217 | 1.0404982 | 0.0085484303 |
| dev1 | 5 | 0.0036816827 | 0.22171811 | 1.3526266 | 0.22399532 | 0.96253622 | 0.007773534 |
| dev1 | 6 | 0.0052843418 | 0.3970003 | 1.6496159 | 0.20433288 | 0.91426851 | 0.0078551722 |
| dev1 | 7 | 0.0064566706 | 0.38511065 | 2.3681573 | 0.17099338 | 0.83742605 | 0.006832021 |
| dev1 | 8 | 0.0041657084 | 0.27896718 | 1.6711981 | 0.2065917 | 0.93891049 | 0.0073570616 |
| dev1 | 9 | 0.0052943953 | 0.40084218 | 1.8999952 | 0.19880374 | 0.95300352 | 0.0079219315 |
| dev1 | 10 | 0.0056370302 | 0.34499924 | 2.0275018 | 0.21061676 | 0.99936226 | 0.0069746677 |
| dev1 | 11 | 0.0037371459 | 0.24046225 | 1.1743716 | 0.19188498 | 0.86275848 | 0.0078702813 |
| dev1 | 12 | 0.0054833033 | 0.38503118 | 2.0760262 | 0.20536885 | 0.9877749 | 0.007365007 |
| fresh1 | 1 | 0.0054856626 | 0.35329761 | 2.0899159 | 0.20843343 | 0.97595302 | 0.0077785226 |
| fresh1 | 2 | 0.0044016903 | 0.33573806 | 1.9496782 | 0.20536237 | 0.96119472 | 0.0071460129 |
| fresh1 | 3 | 0.0057257186 | 0.3854328 | 1.8477614 | 0.18282635 | 0.86339345 | 0.007603892 |
| fresh1 | 4 | 0.0039737109 | 0.22280961 | 1.4246963 | 0.22249424 | 1.0039465 | 0.0083231877 |
| fresh1 | 5 | 0.0043065778 | 0.27735731 | 1.4517848 | 0.2253008 | 0.98977129 | 0.0077868482 |
| fresh1 | 6 | 0.0047752751 | 0.38365726 | 1.7738621 | 0.21787137 | 0.96437 | 0.0085406841 |
| fresh1 | 7 | 0.0059919279 | 0.3475629 | 2.2098547 | 0.17049519 | 0.8304187 | 0.0067674363 |
| fresh1 | 8 | 0.0041436893 | 0.24578722 | 1.5919797 | 0.20920165 | 0.96955026 | 0.0074610851 |
| fresh1 | 9 | 0.0047547441 | 0.40409033 | 1.8070601 | 0.2026338 | 0.92489459 | 0.0081289242 |
| fresh1 | 10 | 0.0057114342 | 0.34045234 | 1.8488777 | 0.20406241 | 0.98916307 | 0.0067520853 |
| fresh1 | 11 | 0.0033921765 | 0.23617502 | 1.3041074 | 0.18585244 | 0.81566177 | 0.0075021389 |
| fresh1 | 12 | 0.0054093944 | 0.37350586 | 1.9770617 | 0.20858264 | 0.96305118 | 0.0077042365 |
| confirm1 | 1 | 0.0055342574 | 0.32716902 | 2.2069846 | 0.20845756 | 0.99021539 | 0.0078729864 |
| confirm1 | 2 | 0.0046354766 | 0.3490466 | 1.6814175 | 0.21395519 | 0.9706031 | 0.0073261503 |
| confirm1 | 3 | 0.0058282829 | 0.40365862 | 2.0048025 | 0.18348223 | 0.85538394 | 0.0079132677 |
| confirm1 | 4 | 0.0042687148 | 0.23680608 | 1.4375214 | 0.21868315 | 0.9665101 | 0.0079677245 |
| confirm1 | 5 | 0.0039104096 | 0.29763799 | 1.3678417 | 0.22100867 | 0.99285136 | 0.0074994761 |
| confirm1 | 6 | 0.004677588 | 0.3315661 | 1.5720091 | 0.21489213 | 0.96665331 | 0.0082484041 |
| confirm1 | 7 | 0.006137892 | 0.34431197 | 2.0407591 | 0.19016294 | 0.88136128 | 0.0074564287 |
| confirm1 | 8 | 0.0042599185 | 0.26134474 | 1.6265929 | 0.19340038 | 0.89783631 | 0.006833007 |
| confirm1 | 9 | 0.0053243352 | 0.40785447 | 2.061593 | 0.21414343 | 1.0053339 | 0.0084029513 |
| confirm1 | 10 | 0.0057297613 | 0.40127818 | 2.1063573 | 0.21537771 | 1.0216255 | 0.0072418481 |
| confirm1 | 11 | 0.0032292381 | 0.1809801 | 1.286833 | 0.19108418 | 0.86384879 | 0.0076639675 |
| confirm1 | 12 | 0.0059916932 | 0.41501529 | 1.9260248 | 0.21067771 | 0.96944071 | 0.0078520399 |

## Wrong controls

The untouched and standalone cases failed at the required acquisition entry. The static case uses the full waveform fit and robust spatial estimation with a reserve proxy. The no-tags ablation retains the oracle electrical and temporal inference. The two joint controls use the oracle front end, covariance prior and block solver, nonlinear re-evaluation, offset elimination and 16 iterations. The first uses Huber weights. The stronger one uses redescending Cauchy weights with a diminishing scale floor for the electrical observations and robust Huber track fitting. It uses every sensor and returns physically admissible trajectories.

| Control | Reward | Pooled misses | Regimes with misses | Regimes with ≥2 misses | V | Q | T | X | U | A |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | interface | — | — | — | — | — | — | — | — |
| standalone_bypass | 0.0 | interface | — | — | — | — | — | — | — | — |
| decoupled_or_static | 0.0 | V, Q, T, X, U, A | 12 | 12 | 0.016773188 | 1.4916031 | 4.9628652 | 0.726684 | 3.3124688 | 0.02681912 |
| no_tags | 0.0 | T, X, U, A | 12 | 12 | 0.005420015 | 0.36078511 | 2.4096874 | 0.59876983 | 2.5594583 | 0.022023049 |
| joint_huber | 0.0 | V, Q, T, U | 12 | 12 | 0.014200869 | 1.3986876 | 2.7132426 | 0.24105175 | 1.2296529 | 0.009023228 |
| strong_competent_baseline | 0.0 | V, Q | 11 | 9 | 0.0081648253 | 0.64965454 | 2.1874558 | 0.22324455 | 1.0707212 | 0.0083185548 |

### Strong baseline by regime

| Regime | V | Q | T | X | U | A | Missed caps |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.008986371 | 0.70994803 | 2.5401763 | 0.22966272 | 1.1268484 | 0.0088738902 | V, Q |
| 2 | 0.0065102521 | 0.55415002 | 1.9051011 | 0.22394884 | 1.0757704 | 0.0074533375 | Q |
| 3 | 0.0083649124 | 0.63709151 | 2.2887526 | 0.20117647 | 0.98006079 | 0.0082309054 | V, Q |
| 4 | 0.0083424711 | 0.71891003 | 2.1936552 | 0.25532321 | 1.2101611 | 0.0093106039 | V, Q |
| 5 | 0.0098673801 | 0.79247448 | 1.84792 | 0.243991 | 1.1122558 | 0.0085091658 | V, Q |
| 6 | 0.0085250437 | 0.75735931 | 2.2645467 | 0.22668086 | 1.0536758 | 0.0087315387 | V, Q |
| 7 | 0.0079981902 | 0.52553922 | 2.5262566 | 0.17929078 | 0.88977171 | 0.0071616061 | V, Q |
| 8 | 0.006165187 | 0.48307388 | 1.8858763 | 0.22696644 | 1.046377 | 0.0080992223 | none |
| 9 | 0.0084407415 | 0.76132471 | 2.2057903 | 0.21882725 | 1.0908781 | 0.0087467664 | V, Q |
| 10 | 0.0077399145 | 0.54828615 | 2.4324698 | 0.23086365 | 1.1141588 | 0.007662061 | Q |
| 11 | 0.0083904598 | 0.6759951 | 1.7043257 | 0.21573094 | 1.0249915 | 0.00889558 | V, Q |
| 12 | 0.0086469801 | 0.63170198 | 2.4545988 | 0.22647251 | 1.1237055 | 0.0081479803 | V, Q |

Full numerical logs are in results/. The supplementary no_tags run invoked the shipped test script directly. The script check.py independently checks the public manifest, executable syntax, CPU metadata and the twelve numeric limits against the published table. The controls establish mechanical discrimination only. No blind frontier-model trial has been performed. The authored task and smoke test contain no published paper identifiers or hidden cases. See PUBLIC-HANDOFF.md for the public inventory.
