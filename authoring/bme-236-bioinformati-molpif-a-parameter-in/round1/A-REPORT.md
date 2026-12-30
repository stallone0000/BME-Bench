# Role A · Round 1 evidence

## Scientific task

One request to the existing ScoreModel produces audited conditional occupancies and a single equally weighted ensemble of eight molecular histories. The endpoint Gaussian and Dirichlet interpolation law, fixed scaffold, atom vocabulary, upstream class, two extension methods and GaussianSmearing channel 10 remain on the same interface. This is offline constrained conditional inference on ARM64 CPUs. It does not train a generator or estimate biological efficacy. PROVENANCE.md distinguishes the retained source operators from the new observation model.

The generator uses the original 63-heavy-atom ligand and its 319 nearby receptor centers for 768 cases. The other cases draw from a library of embedded drug-like molecules with local screened pocket shells. The motion model rotates complete distal branches around non-ring single bonds and checks covalent lengths at all four epochs. These are kinematic trajectories. Neither time evolution nor the simulated readouts are experimental measurements.

The geometry audit (geometry-r1.py and logs/r1/coverage/coverage.json) found motion in 2,953 of 3,072 development cases, including 428 with equal endpoint coordinates but different pasts. It observed all 13 free-atom classes, 890 disconnected masks, three without free edges and four N=14 stress cases. Maximum anchor deviation was zero and maximum bond-length drift was below 2.82e−14 Å.

The four hidden conditions assign different dwell profiles to early, late, split and approximately uniform exposures. An atom's first contact consumes its uncontacted probability mass. A corrupted epoch label informs inference, while the type-resolved first-hit distribution describes a new exposure on the inferred path. A link restraint measures the inverse-sixth-power average across all four epochs. Adjacent measurement rows share assignment variables. The old per-pose matrix of independent row weights cannot represent these links. Even particles with valid topology must satisfy every bounded link. This is a batch posterior over complete trajectories with irreversible first hits, without a streaming claim.

The eight particles must simultaneously preserve coordinates, type KL, free-pair bonds, terminal contacts and type-resolved first hits. Each axis has a pooled limit and a separate ceiling on the maximum timing-group mean. Every particle retains a single trajectory, permutation, scaffold, inventory and graph throughout. The new physics and hard support are structural changes. Some absolute limits are larger than in Round 0 because the feasible support and posterior changed.

## Computation and independent checks

The oracle constructs suffix log partitions indexed by the used set and final atom. It propagates prefix probabilities and earlier-slot occupancies for the bond audit. It draws a stratified dictionary of 3,072 admissible whole histories, searches over coordinated replacements with six starts and then refines legal label swaps and trajectory changes. Squared-error terms use Gram products, joint covalent edges use bit sets, and type losses use count tables. No solution component reads the suite, its seed or the grader.

The private verifier uses a separate prefix partition and backward probability transport carrying future edge contributions. It computes reference means independently of candidate outputs. It checks the protected prefix and two scientific sources by digest, exercises a live reconstruction dispatch spy, validates all hard constraints and replays 24 cases in reverse relative order. A private SciPy enumeration over 12 six-atom cases evaluated 35,280 hypotheses, including diffuse and sharp observations. The maximum absolute errors for mass, bonds, first-hit mean and first-hit variance were 1.63e−13, 6.57e−14, 4.58e−15 and 7.82e−15 or less. See brute-r1.py and logs/r1/brute.txt.

## Protocol and limitations

Read the previous B-REPORT.md before editing. The previous B and C reviews apply to Round 0. The Round 1 verifier here is a working author-side implementation for independent review. All reported runs used direct Docker solve and test entrypoints, without a new Harbor agent trial. The runner sets the requested image tag, automatic removal, two CPUs, four two-thread variables, 4 GiB and disabled networking. The worker and verifier share a container. The task prohibits test access and assumes a compliant runtime environment.

A preliminary holdout derived from the earlier contract (seed 3303938829) passed, with only 14.661% headroom on the worst type group at 0.05490. It is retained as calibration evidence in logs/r1/preliminary. The final group type limit is 0.05550, with pooled type unchanged. The new validation seed is the first 32 bits of the final contract digest, big endian. The validation measurements did not change the final limits. The archived winner's main worker began before that last public type-limit edit. It does not read the contract. Its independent grading stage used the final five pooled and five group limits, checked programmatically against the current contract. The repeat oracle runs both use the final image. All reported margin claims concern these finite suites.

## Archived control and discrimination

The archived replay returned 1.0 with 63/63 checks. All 48 group values, four pooled values and both maximum posterior errors matched the original Harbor receipt exactly. The same three source files produced the following results on the hardened task. The other rows are separate Round 1 controls.

| Control | Reward | Passed | Wall s | X | Y | B | R | F |
|---|---|---|---|---|---|---|---|---|
| r0_winner | 0.0 | 9/36 | 210.7 | 8.333997 | 1680649 | 110311.3 | 19912.78 | 436.723 |
| strong_competent_baseline | 0.0 | 21/36 | 70.112 | 0.01123163 | 0.04615658 | 0.03679679 | 0.01537626 | 0.01885033 |
| decoupled_or_static | 0.0 | 26/36 | 80.819 | 0.007253253 | 0.3429791 | 0.02537248 | 0.0117277 | 0.02968249 |
| standalone_bypass | 0.0 | 34/36 | 107.998 | 0.00819532 | 0.04397226 | 0.02798116 | 0.01166693 | 0.01579051 |
| nop | 0.0 | 4/15 | 11.498 | — | — | — | — | — |

The winner completed the main and reverse workers. It missed the probability tolerance on 3070 of 3,072 cases and violated the bounded distance likelihood in 3054. Its maximum occupancy error was 0.961112 and maximum bond error was 0.989962. Its numerical loss values are diagnostic even where support failed.

The strong baseline passed the exact posterior, trajectory support, integration and replay gates. Failed axes by regime follow.

| Timing | Failed axes | X | Y | B | R | F |
|---|---|---|---|---|---|---|
| front | X, B, R | 0.0111738 | 0.0452983 | 0.0371081 | 0.0153029 | 0.0183668 |
| back | X, B, R | 0.0114057 | 0.0464517 | 0.0366907 | 0.0154449 | 0.0193797 |
| split | X, B, R | 0.0111068 | 0.0452910 | 0.0373375 | 0.0153911 | 0.0187241 |
| uniform | X, B, R | 0.0112402 | 0.0475853 | 0.0360508 | 0.0153661 | 0.0189306 |

The structural baseline trades type and first-event accuracy for endpoint and graph accuracy. The standalone control passes all numerical checks and fails precisely the prefix and live dispatch gates. The unchanged starter raises NotImplementedError. See a-controls/README.md for installers and replay details.

## Determinism and resource checks

| Run | Seed | Reward | Wall s | Main s | Replay s | Main peak MiB | Main array SHA-256 |
|---|---|---|---|---|---|---|---|
| dev2 | 632019 | 1.0 | 96.562 | 52.578 | 2.856 | 1045.95 | 5f918a174c78b55d16d2324a0cdacb335644a9c0cd45dbff6396b981daf5d490 |
| dev3 | 632019 | 1.0 | 99.165 | 56.85 | 4.062 | 1048.35 | 5f918a174c78b55d16d2324a0cdacb335644a9c0cd45dbff6396b981daf5d490 |
| fresh1 | 637601072 | 1.0 | 104.643 | 56.664 | 2.908 | 1054.21 | 0c5131e2c01975c8301336474f78f23cdeb45296d63bb6e15e8de51d15502d5a |
| fresh2 | 637601072 | 1.0 | 98.661 | 51.059 | 2.936 | 1056.03 | 0c5131e2c01975c8301336474f78f23cdeb45296d63bb6e15e8de51d15502d5a |

All four runs passed 36/36 checks. The two main output digests match within each seed, as do the two replay digests. Every reversed-order audit had zero mismatches. Minimum runtime margin was 5.73× across the 600 s total, 500 s main and 60 s replay clocks. Maximum occupancy and bond discrepancies were 7.77e-15 and 1.32e-14. Each case took at most 10400 serialized bytes.

## All 25 continuous ceilings

Each cell gives loss and percentage headroom, computed before display rounding as 100 × (1 − loss / limit). For each axis the two binding statistics are the pooled mean and the maximum of the four regime means. Their 20 margins across both suites range from 16.369% to 20.867%. Across both suites all 50 comparisons lie between 16.369% and 26.233%. Two individual margins exceed 24%, both for the fresh front-loaded group. They are 24.26% for coordinates and 26.23% for types. The back-loaded group sets those two worst-case checks at 18.47% and 20.75% respectively. No individual margin exceeds 28%. Probability, support, replay and integration checks are hard feasibility requirements.

| Run | Scope | X | Y | B | R | F |
|---|---|---|---|---|---|---|
| Both | Pooled limits | 0.01005 | 0.05380 | 0.03435 | 0.01432 | 0.01940 |
| Both | Regime limits | 0.01024 | 0.05550 | 0.03495 | 0.01458 | 0.01977 |
| dev2 | pooled | 0.0081953 (18.45%) | 0.0439723 (18.27%) | 0.0279812 (18.54%) | 0.0116669 (18.53%) | 0.0157905 (18.61%) |
| dev2 | front | 0.0081960 (19.96%) | 0.0427709 (22.94%) | 0.0281086 (19.57%) | 0.0116719 (19.95%) | 0.0151217 (23.51%) |
| dev2 | back | 0.0082474 (19.46%) | 0.0445123 (19.80%) | 0.0279728 (19.96%) | 0.0116923 (19.81%) | 0.0165339 (16.37%) |
| dev2 | split | 0.0081063 (20.84%) | 0.0428349 (22.82%) | 0.0285097 (18.43%) | 0.0116060 (20.40%) | 0.0155884 (21.15%) |
| dev2 | uniform | 0.0082316 (19.61%) | 0.0457709 (17.53%) | 0.0273336 (21.79%) | 0.0116976 (19.77%) | 0.0159180 (19.48%) |
| fresh1 | pooled | 0.0081309 (19.10%) | 0.0425738 (20.87%) | 0.0277777 (19.13%) | 0.0116585 (18.59%) | 0.0158171 (18.47%) |
| fresh1 | front | 0.0077553 (24.26%) | 0.0409406 (26.23%) | 0.0275842 (21.08%) | 0.0114576 (21.42%) | 0.0151851 (23.19%) |
| fresh1 | back | 0.0083484 (18.47%) | 0.0439819 (20.75%) | 0.0274825 (21.37%) | 0.0117669 (19.29%) | 0.0164349 (16.87%) |
| fresh1 | split | 0.0082766 (19.17%) | 0.0421841 (23.99%) | 0.0278355 (20.36%) | 0.0117019 (19.74%) | 0.0157671 (20.25%) |
| fresh1 | uniform | 0.0081433 (20.48%) | 0.0431885 (22.18%) | 0.0282086 (19.29%) | 0.0117077 (19.70%) | 0.0158814 (19.67%) |

## Reproduction

Contract SHA-256 is `2601053052e5509251f87fd33d80e5905368da48a3e796ec3395d708971f7adb`. Run `bash run-r1.sh build`, `bash replay-r0.sh`, `bash verify-r1.sh r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop dev2 dev3 fresh1 fresh2`, `python3 audit.py` and `python3 report-r1.py` here. The receipts live in logs/r1. The fresh run copies the test directory inside its container and changes only SEED. Use `docker rmi -f bmebench-a-bme-236-bioinformati-molpif-a-parameter-in:r1 || true` after verification.
