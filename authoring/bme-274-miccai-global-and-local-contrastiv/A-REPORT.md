# Role A engineering report

## Fit and execution

T11_BHI, neuro-signal, CPU only. The seed flagged a potential GPU need. All executed operators fit comfortably on two CPU cores. The source of record and paper mapping are in PROVENANCE.md. This is an adaptation of the cross-modal inference and contrastive stages. The paired UK Biobank archive and unavailable pretrained weights are unnecessary. The experiment measures reconstruction from simulated ECG, with no implication of diagnostic performance or volumetric EF accuracy.

The private generator samples five latent cardiac factors with independent mechanical scatter. It synthesizes eight independent lead projections of P/QRS/T components and derives the four remaining limb leads. It also maps the factors into a 13-phase mid-slice LV endocardial contour with eight angle-dependent radii, delayed regional shortening, ejection and filling. Raw ECG has 250 Hz sampling, five full R-R intervals, rate adaptation, drift, mains, muscle noise and time-varying contact failures. No waveform or cine is downloaded. Each suite uses 6,144 calibration and 6,144 disjoint query subjects across twelve sites.

The fixed BeatWindows path in gating.py executes the upstream sorted R-to-R patch extraction, inclusive second endpoint and linear interpolation for every interval. It preserves all beats and leads. The two editable stages implement ECGHeartBeatRepresentation.forward and EmbeddingsReduction.project. The fixed interface passes the MRI spatial means to projection. The grader derives both sets of physical features itself and evaluates the upstream symmetric global and local losses. Their forward ASTs match the pinned source. Both are independently binding. A standalone implementation cannot replace either submitted hook. The verifier checks fixed module hashes, copies only two files, runs inference in a separate low-privilege process, sends only calibration labels, receives fixed-size raw floats and checks geometry before loss evaluation. This process separation assumes a trusted host.

The reference measures QRS time scales and fits a local recovery wave jointly across leads with baseline and atrial nuisance terms. It rejects unreliable leads in timing estimation and inconsistent rate-corrected peaks before robust aggregation. Conditional covariance estimates restore missing leads. Calibrated kernel maps separate static size from contraction. A low-dimensional fractional contraction manifold recovers regional delays. A second prediction of absolute displacement reduces dependence on size estimates. The estimated fields must simultaneously maintain phase discrimination and patient geometry.

## Calibration and reproducibility

The initial classical control actually beat the first reference on size. The pilot showed instability in phase and area-change maxima. After improving the reference, development scores were used to tighten all axes. Independent stress seed 798232833511324 was drawn after freezing the numerical reference. Development uses 274013. Both suites were measured during calibration before final threshold lock. No regime-specific ceilings or seed-specific paths. The private fresh/ tree differs from tests/ only by the root seed. The final two repeats on each suite used the same frozen limits and produced identical printed rows and aggregates within each pair.

Headroom below is 100 × (limit − score) / limit. All six errors are lower-is-better. Maximum means the largest batch score for that axis. Each batch is separately constrained by the corresponding ceiling.

| Statistic | Axis | Limit | Dev | Margin | Stress | Margin |
|---|---|---:|---:|---:|---:|---:|
| Mean | ED radius | 0.6 | 0.4996527 | 16.72% | 0.4889860 | 18.50% |
| Mean | Area change | 2.09 | 1.7417666 | 16.66% | 1.6904401 | 19.12% |
| Mean | Regional motion | 0.208 | 0.1729274 | 16.86% | 0.1700672 | 18.24% |
| Mean | Increment | 0.091 | 0.0752412 | 17.32% | 0.0738804 | 18.81% |
| Mean | Patient CE | 2.66 | 2.2027717 | 17.19% | 2.1995590 | 17.31% |
| Mean | Phase CE | 0.54 | 0.4466159 | 17.29% | 0.4421230 | 18.13% |
| Maximum | ED radius | 0.66 | 0.5489465 | 16.83% | 0.5190798 | 21.35% |
| Maximum | Area change | 2.54 | 2.1035632 | 17.18% | 2.0737688 | 18.36% |
| Maximum | Regional motion | 0.253 | 0.2097655 | 17.09% | 0.2049354 | 19.00% |
| Maximum | Increment | 0.106 | 0.0875316 | 17.42% | 0.0863450 | 18.54% |
| Maximum | Patient CE | 3.22 | 2.6699971 | 17.08% | 2.6716141 | 17.03% |
| Maximum | Phase CE | 0.612 | 0.5080229 | 16.99% | 0.5015627 | 18.05% |

Exactly zero violations on all four runs for finite float type and shape, radius range, sector ED upper bound, cyclic phase and angular differences. These are binary checks without percentage slack. Each repeat returned 1.0. Timing and memory include the main verifier and worker in a container with a 3 GiB hard limit, no swap extension and no GPU. Wall seconds below include Docker startup and teardown with one-second resolution.

| Run | Wall s | Grading loop s | cgroup peak bytes | 600 s / wall |
|---|---:|---:|---:|---:|
| dev1 | 48 | 43.19 | 1106513920 | 12.50× |
| dev2 | 60 | 54.54 | 1109315584 | 10.00× |
| fresh1 | 57 | 52.76 | 1104756736 | 10.53× |
| fresh2 | 54 | 48.06 | 1117876224 | 11.11× |
| blind1 | 50 | 46.48 | 1113358336 | 12.00× |
| blind2 | 44 | 38.39 | 1116692480 | 13.64× |

### Additional blind validation after freezing thresholds

Seed 10675748814497716 was drawn independently after the threshold lock. Only the root seed changed. Two additional isolated runs used the corrected runner directly, passed every binary check and returned identical printed scores. No further tuning was performed.

| Axis | Mean | Margin | Maximum | Margin |
|---|---:|---:|---:|---:|
| ED radius | 0.4972826 | 17.12% | 0.5237625 | 20.64% |
| Area change | 1.6521370 | 20.95% | 1.9420481 | 23.54% |
| Regional motion | 0.1704668 | 18.04% | 0.2022213 | 20.07% |
| Increment | 0.0733690 | 19.37% | 0.0817168 | 22.91% |
| Patient CE | 2.1983652 | 17.35% | 2.5805693 | 19.86% |
| Phase CE | 0.4420924 | 18.13% | 0.5007412 | 18.18% |

## Wrong controls

Every control ran inside a fresh instance of the same dev image. For completed numerical runs the order is ED radius, area change, regional motion, increment, patient CE, phase CE.

| Control | Reward | Evidence |
|---|---:|---|
| nop | 0.0 | Untouched first hook raises NotImplementedError |
| standalone_bypass | 0.0 | Complete standalone reference passes isolated smoke. Untouched submitted hook fails |
| decoupled_or_static | 0.0 | Pooled 0.852680 / 6.742621 / 0.621524 / 0.323746 / 6.473790 / 0.833151. Worst 1.204759 / 9.849430 / 0.726799 / 0.371784 / 6.827334 / 0.939974. 12/12 sites miss at least two ceilings |
| strong_competent_baseline | 0.0 | Pooled 0.534981 / 3.178737 / 0.326293 / 0.130434 / 3.077324 / 0.497631. Worst 0.580854 / 3.459633 / 0.366585 / 0.140886 / 3.566314 / 0.584032. 12/12 sites miss at least two ceilings |

The static control learns subject size by template ridge regression and applies the site's mean fractional motion. The strong solver uses beat filtering, robust median and residual weights, phase and absolute-time views, morphology descriptors and multiple linear plus radial kernels. It selects activation-heavy, recovery-heavy or balanced kernels and regularization separately for ED and motion by exact leave-one-out errors. Predictions span the full cine, with physical clipping. Both numerical controls completed every case with valid geometry.

| Regime | Strong scores | Missed ceilings |
|---|---|---|
| 0 Mixed resting | 0.498939 / 2.976160 / 0.308883 / 0.122770 / 2.877921 / 0.478292 | Area change, Regional motion, Increment |
| 1 Fast cycle | 0.468685 / 2.622187 / 0.292448 / 0.113747 / 2.589135 / 0.415701 | Area change, Regional motion, Increment |
| 2 Slow cycle | 0.540919 / 2.901518 / 0.308633 / 0.125321 / 3.095617 / 0.517746 | Area change, Regional motion, Increment |
| 3 RR variability | 0.580854 / 3.410593 / 0.336207 / 0.140313 / 3.085264 / 0.485469 | Area change, Regional motion, Increment |
| 4 Respiratory wander | 0.564294 / 3.300544 / 0.335284 / 0.135969 / 3.072417 / 0.500068 | Area change, Regional motion, Increment |
| 5 Muscle noise | 0.518192 / 3.218078 / 0.322420 / 0.129106 / 3.010277 / 0.471862 | Area change, Regional motion, Increment |
| 6 Gain and electrical axis | 0.488021 / 2.634423 / 0.289876 / 0.112545 / 2.828714 / 0.468363 | Area change, Regional motion, Increment |
| 7 Intermittent contact | 0.559972 / 3.453131 / 0.346488 / 0.138701 / 3.227187 / 0.493184 | Area change, Regional motion, Increment, Patient CE |
| 8 Aberrant complexes | 0.563785 / 3.459633 / 0.323078 / 0.135115 / 3.104662 / 0.542201 | Area change, Regional motion, Increment |
| 9 Dilated low shortening | 0.541619 / 3.435374 / 0.337209 / 0.136083 / 3.198860 / 0.546862 | Area change, Regional motion, Increment |
| 10 Delayed asymmetric contraction | 0.556602 / 3.307825 / 0.348401 / 0.134650 / 3.271522 / 0.467797 | Area change, Regional motion, Increment, Patient CE |
| 11 Opposing regional deficit | 0.537894 / 3.425385 / 0.366585 / 0.140886 / 3.566314 / 0.584032 | Area change, Regional motion, Increment, Patient CE |

## Audit trail

Use the authorized ARM64 base and build environment/ under the sole designated dev tag. Private run.sh accepts the run names shown above and writes final-logs/. The image runs offline with two cores and all four requested thread environment variables at two. A temporary log path alias was used only to read the standard reward file during oracle collection. The saved runner reads /logs/verifier/reward.txt directly. The verifier always wrote the standard path. Harbor 0.28.0 parsed the task config. Testing used direct Docker runs. No blind frontier trial was performed. PUBLIC-HANDOFF.md contains the public manifest. Upstream licensing and the distinction between proceedings year and conference year are noted in PROVENANCE.md.
