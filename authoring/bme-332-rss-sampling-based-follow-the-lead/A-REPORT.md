# Role A engineering record

## System

The full paper and source pass the CPU fit gate. See PROVENANCE.md for source mapping. Each case has a new mount frame, a 187.5 mm three-section shaft, 961 calibration observations, 13 geometric knots and 49 servo states. Curves 1–4 sustain bending in varying planes, 5–8 include reversals, 9–10 reverse twice and 11–12 change section curvature abruptly. Load excursions, cross-talk, strain readout corruption and independent rates of drag and relaxation vary. The phantom models a guide that retains motor history. It tests mechanical inference and motion planning in simulation only.

The worker dispatches through the planner and drive methods in the cleaned source. Controller.expand runs the extracted interpolation and compute_base_pose_for_tip_pose. The separate verifier process recomputes those poses from the returned sparse states, advances the hidden transmission, and calls the pinned forward_kinematics_from_base and compute_shape_distance_fast routines on each tick. No submitted score or cloud is accepted. Homogeneous points use the true sample count. The controller has exact nominal tip alignment. Unknown bends alter both the realized tip and active body. A standalone file cannot change either starter entry point. Trusted tests use separate imports and numeric arrays without pickle. These checks assume the documented workspace and process rules.

The reference searches a seeded library of 1,025 shapes using active portions in transported tip frames. It refines the full sequence with damped nonlinear least squares using grouped perturbations of alternating knots, tool direction and a rotational lever arm on the base. The distal-to-proximal batch geometry was compared with the upstream implementation at 128 random poses including straight sections. Maximum position discrepancy was 1.14e-13 mm. A robust fit profiles out the linear coupling terms while estimating friction scales and two time constants per channel. It uses filtered regressors to keep corrupted sensor readings out of the next state, then solves the coupled inverse drive at each tick.

## Calibration and repeatability

Headroom is 100 × (ceiling − observation) / ceiling. Values below use the actual deterministic replays. Each column summarizes twelve independent paths. All six pooled quantities and their case ceilings must pass, plus every physical stop. No timing score. Exact schema, initialization, finite values and rotation constraints passed 12/12 in each run. These discrete requirements have no percentage margin.

| Quantity | Ceiling | Dev | First stress | Fresh stress |
|---|---:|---:|---:|---:|
| tip | 0.272 | 0.22567061 (17.03%) | 0.21247016 (21.89%) | 0.22086731 (18.80%) |
| body | 0.88 | 0.72162375 (18.00%) | 0.71629572 (18.60%) | 0.72443811 (17.68%) |
| direction | 0.058 | 0.04759577 (17.94%) | 0.047331336 (18.39%) | 0.047616536 (17.90%) |
| base acceleration | 0.65 | 0.53228156 (18.11%) | 0.52951409 (18.54%) | 0.53466731 (17.74%) |
| motor slew | 0.123 | 0.10164957 (17.36%) | 0.10077333 (18.07%) | 0.09876923 (19.70%) |
| bend | 0.0029 | 0.0023705395 (18.26%) | 0.0022624958 (21.98%) | 0.0023066491 (20.46%) |

Worst observed case or sample for each cap follows.

| Quantity | Ceiling | Dev | First stress | Fresh stress |
|---|---:|---:|---:|---:|
| tip | 0.318 | 0.25502258 (19.80%) | 0.25581283 (19.56%) | 0.25776727 (18.94%) |
| body | 1.44 | 1.172689 (18.56%) | 1.1817479 (17.93%) | 1.181775 (17.93%) |
| direction | 0.069 | 0.056948687 (17.47%) | 0.056585058 (17.99%) | 0.056435392 (18.21%) |
| base acceleration | 0.893 | 0.71484509 (19.95%) | 0.6936302 (22.33%) | 0.73575921 (17.61%) |
| motor slew | 0.177 | 0.14710293 (16.89%) | 0.14147222 (20.07%) | 0.13590519 (23.22%) |
| bend | 0.00315 | 0.00252549 (19.83%) | 0.0025021484 (20.57%) | 0.0024583847 (21.96%) |
| nominal pair | 1.59 | 1.279758 (19.51%) | 1.2431693 (21.81%) | 1.2918869 (18.75%) |
| motor pair | 2.46 | 2.0283177 (17.55%) | 1.87758 (23.68%) | 1.6981761 (30.97%) |
| actual pair | 1.59 | 1.2802995 (19.48%) | 1.2419628 (21.89%) | 1.2935412 (18.65%) |
| bend peak | 0.00525 | 0.0044374383 (15.48%) | 0.0040049248 (23.72%) | 0.004155112 (20.86%) |
| tip peak | 0.73 | 0.58089769 (20.42%) | 0.5560567 (23.83%) | 0.55486146 (23.99%) |
| corridor | 6.45 | 5.2047447 (19.31%) | 5.0681158 (21.42%) | 5.243828 (18.70%) |
| translation step | 7.0 | 5.6751405 (18.93%) | 5.6178196 (19.75%) | 5.7248348 (18.22%) |
| rotation step | 0.102 | 0.082968781 (18.66%) | 0.084069776 (17.58%) | 0.083958644 (17.69%) |
| motor step | 0.399 | 0.32892394 (17.56%) | 0.3186376 (20.14%) | 0.24318106 (39.05%) |

All six pooled margins and all six worst-case metric margins are within 15–24% across all suites. On the last fresh draw the separate instantaneous motor travel and step safeguards have 30.97% and 39.05% clearance. Those absolute limits must also accommodate the development instruments, where they have 17.55% and 17.56% clearance. The motor slew objective remains binding.

Development seed 218451. First stress seed 118516905 was drawn after the initial freeze. Three absolute motor, tip and bend guards were subsequently tightened. The six pooled and six per-case metric ceilings stayed fixed. Fresh seed 893619846 was drawn after the final freeze without changing the oracle or criteria afterward. All runs used separate offline containers. Each pair produced identical unrounded numeric rows.

| Seed | Run 1 seconds | Run 2 seconds | Peak MiB | Rewards |
|---|---:|---:|---:|---|
| 218451 | 4.428 | 7.044 | 146.00 | 1.0 / 1.0 |
| 118516905 | 8.001 | 3.899 | 146.25 | 1.0 / 1.0 |
| 893619846 | 6.240 | 4.653 | 146.31 | 1.0 / 1.0 |

The longest verification took 8.001 seconds, giving 75.0× timeout headroom. The cgroup peak includes both processes. The smoke and tests/test.sh run also wrote 1.0. See results/entrypoint. Rebuild with the tag bmebench-a-bme-332-rss-sampling-based-follow-the-lead:dev from environment and run ./run MODE SEED here. CPU limit 2, four thread variables set to 2, network disabled, 2850 MiB cgroup. Recorded logs are in results. No GPU, downloads or custom compose file.

## Mechanical controls

All controls were run on the development seed. The last column counts cases over at least two of the six **case** metric ceilings, excluding any additional hard-stop failures.

| Control | Reward | Tip | Body | Direction | Base | Slew | Bend | Cases ≥2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nop | 0.0 | — | — | — | — | — | — | — |
| standalone_bypass | 0.0 | — | — | — | — | — | — | — |
| decoupled_or_static | 0.0 | 6.31511015 | 3.2718591 | 0.0963859315 | 0.532281564 | 0.0937804774 | 0.0896158748 | 12 |
| rate_model | 0.0 | 1.45670108 | 1.09408196 | 0.0510778406 | 0.532281564 | 0.100608544 | 0.0183738894 | 12 |
| strong_competent_baseline | 0.0 | 0.800229142 | 0.897445451 | 0.0487392137 | 0.532281564 | 0.101323635 | 0.00909276247 | 11 |

The untouched starter and the independent geometric planner both leave the required path method unimplemented. The static solver has the full geometry optimizer and fits a dense constant transfer matrix. The rate model additionally uses robust autoregression, rate, saturation, cubic loss and load interactions. The strongest control uses the reference's full sampled and refined planner, robust multichannel regression including a smoothed guide, nonlinear load and rate features, and a bounded nonlinear inverse with an analytic Jacobian. Its shared guide and friction scales miss channel-specific histories. It exceeds pooled tip, body and bend limits. The gate relies on real measured performance and does not test solver identity.

| Case | Tip | Body | Direction | Base | Slew | Bend | Failed case metrics |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.288492954 | 0.388769797 | 0.0407886567 | 0.510933508 | 0.0729382067 | 0.00368161831 | bend |
| 2 | 0.931685138 | 0.700180743 | 0.0502354355 | 0.655908878 | 0.0896396399 | 0.0147537053 | tip, bend |
| 3 | 0.957726155 | 0.796038677 | 0.0427821348 | 0.548519936 | 0.0865848658 | 0.00762291433 | tip, bend |
| 4 | 0.540837047 | 0.56810413 | 0.0462454421 | 0.495626827 | 0.0622553891 | 0.00622873548 | tip, bend |
| 5 | 0.716074283 | 0.762665385 | 0.0476515017 | 0.590557448 | 0.115832078 | 0.0077455984 | tip, bend |
| 6 | 0.658324458 | 0.789729506 | 0.0468942154 | 0.433967182 | 0.101788023 | 0.0110918444 | tip, bend |
| 7 | 0.773054675 | 0.867448092 | 0.0506406302 | 0.714845093 | 0.140306063 | 0.00769403664 | tip, bend |
| 8 | 0.438132276 | 0.861370318 | 0.0477601278 | 0.494665132 | 0.111486493 | 0.00536682963 | tip, bend |
| 9 | 2.12164404 | 1.63803476 | 0.051505451 | 0.537325271 | 0.0801289006 | 0.021560918 | tip, body, bend |
| 10 | 0.403084471 | 0.782442515 | 0.0442040072 | 0.417636008 | 0.0731964853 | 0.00712247442 | tip, bend |
| 11 | 0.861580223 | 1.3077617 | 0.0587730863 | 0.49298169 | 0.146499471 | 0.00857605601 | tip, bend |
| 12 | 0.91211398 | 1.30679979 | 0.057389876 | 0.494411801 | 0.135228009 | 0.00766841872 | tip, bend |
