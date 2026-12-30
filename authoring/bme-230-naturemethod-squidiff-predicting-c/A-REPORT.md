# Role A report for Round 2

## Result

The unchanged Round 1 winner scored 0.0. All six plates exceeded at least one continuous limit, and every pooled score failed. The stronger approximation passed the hard constraints and failed continuous limits on 6 plates. The oracle passed all 53 checks on both development and fresh validation plates twice. All seven private controls earned 0.0. These results cover the Role A verifier. Independent Role B review and a new solver trial remain outstanding.

## Scope and provenance

I read the complete prior B report before editing. The archived task stays intact. The original modules, CPU engine and trained checkpoint match Round 1 byte for byte. I rechecked the upstream commit recorded in PROVENANCE.md and retained the private license. The original semantic encoder and both directions of the diffusion clock reconstruct the atlas used in the observation law and expression score. The task runs on the ARM64 compbio-gpu base with two CPU cores. All aliquots, instrument laws and calibration values are synthetic. They carry no claim of clinical validation.

The public surface remains three method bodies and a one-well shape and normalization check. PUBLIC-HANDOFF.md lists the public files. The archive members and task files passed the identity scan. The private tests adapt the previous harness, edge cases, atlas calibration and conditional losses. They include a new forward generator and inference reference. The prior B and C reports and status files are historical.

## Structural changes

1. The current flow order determines which old chamber feeds the inlet and which already-updated chambers feed the other two. A response tensor couples the upstream state, old local state and new local state. Inventory acceptance normalizes the whole triple after that interaction. A product of independent lineage transitions misses both the path weights and the old-state denominator.
2. A service event splits two uncertain cartridge assignments. Paths, cumulative uptake and residual valve signal persist across service. An optical continuity measurement depends on both rows and the exact intermediate well volume. The plate balance observes the sum of those volumes. A scalar evidence per well and reader row cannot represent that information.
3. The worker must conserve every observed individual volume and the common balance to 1e−5. The maximum plate combines 12 wells, 10 visits, 24 genes, supply 10, and four possible rows per well on each cartridge. Its three groups of four sockets per cartridge admit 24⁶ = 191,102,976 paired registrations before volume uncertainty. The chamber, mode and inventory state alone has 351,384 possibilities per well. Memory and time apply to the whole worker.
4. The system remains offline. Cumulative spend is irreversible, and the second cartridge informs pre-service estimates. The task uses conservation and compute bounds for the resource requirement.

## Hidden plate design

| Plate | Wells × visits | Genes | Supply | Challenge |
|---|---|---|---|---|
| return_lag | 6 × 5 | 4 | 5 | Upstream maturation propagates through successive chambers and feeds the next inlet. |
| direction_changes | 6 × 6 | 7 | 5 | Chamber order and the response to upstream phase vary across visits. Registered pulses interrupt the uncertain periods. |
| depletion_front | 6 × 6 | 5 | 4 | Alternating uptake and preference for a single active chamber compete as the well approaches exhaustion. |
| delayed_panel | 6 × 10 | 24 | 10 | The final two visits have much higher transcript gain, so post-service evidence influences early estimates. |
| optical_continuity | 8 × 4 | 2 | 4 | A stable valve is visible only through the second reader and an ambiguous continuity check. |
| crossed_banks | 12 × 10 | 24 | 10 | The second cartridge shifts the boundaries of four-row socket groups. Both banks and the common balance constrain each posterior. |

## Validation method

The solution applies upstream-indexed transition matrices in the current order and propagates the transpose in reverse order. It joins left and right messages at the break, carrying the conditional volume through a log-space sum over two occupied row sets. The verifier rotates the chamber axes, slices destinations by activity, and combines volume polynomials by convolution over remaining reader sets. It propagates evidence from all other wells before reducing to the required marginals. These implementations share the mathematical law and frozen modules. They were written in the same authoring pass.

A third calculation in r2/brute.py enumerates 24⁴ paths per well on a restricted-support two-well, three-visit assay, both permutations of both cartridges and both compatible volume splits. All eight joint alternatives have positive posterior mass. Maximum absolute differences were 7.78e−16 or smaller for the verifier and 1.12e−15 or smaller for the oracle. See r2/logs/brute.log.

The dev seed is 71952491. After freezing the task I drew 348350398 for the fresh suite. Only the scored base seed changes. The boundary fixtures are identical. Repeated runs match byte for byte on concatenated numerical outputs for each suite, including every scored plate. The two different suites have different output digests. Each run also includes an internal identical-input replay and direct input immutability check.

| Run | Reward | Checks | Wall s | Worker s | RSS MiB | Container MiB | Verifier margin | Worker margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev1 | 1.0 | 53/53 | 62 | 28.6 | 864.4 | 980.3 | 9.68× | 13.99× |
| fresh1 | 1.0 | 53/53 | 65 | 29.39 | 852.9 | 978.9 | 9.23× | 13.61× |
| dev2 | 1.0 | 53/53 | 59 | 27.43 | 859.2 | 980.0 | 10.17× | 14.58× |
| fresh2 | 1.0 | 53/53 | 56 | 22.78 | 851.3 | 1027.0 | 10.71× | 17.56× |

Verifier margin uses 600 seconds divided by the shell time around test.sh. Worker margin uses 400 seconds divided by the full subprocess wall clock including startup. RSS limit is 2048 MiB. The lowest measured margins are 9.23× and 13.61× respectively. Each manual container ran offline with automatic removal, a signal cleanup trap, 4 GiB, two CPUs and all four required thread settings at two.

## Continuous limits

Each plate uses expected conditional losses for all five outputs. Each reference risk is strictly positive. Plate limits are 1.24 times the plate risk. Pool limits are 1.20 times the sum of reference risks compared with the corresponding sum of submission losses. The margin is 100 × (1 − observed ratio / limit). Across 140 comparisons it ranges from 16.6667% to 19.3548%. Exact constraints and resource limits are checked separately.

| Loss | Worst pool | Worst plate | Pool margin | Plate margin |
| --- | --- | --- | --- | --- |
| Expression | 1.00000000 | 1.00000000 | 16.6667% | 19.3548% |
| Phase | 1.00000000 | 1.00000000 | 16.6667% | 19.3548% |
| Activity | 1.00000000 | 1.00000000 | 16.6667% | 19.3548% |
| Capture | 1.00000000 | 1.00000000 | 16.6667% | 19.3548% |
| State | 1.00000000 | 1.00000000 | 16.6667% | 19.3548% |

## Adversarial controls

| Control | Reward | Checks | Wall s | Failed plates | Plates over score limits |
| --- | --- | --- | --- | --- | --- |
| r1_winner | 0.0 | 16/53 | 45 | 6 | 6 |
| strong_competent_baseline | 0.0 | 26/53 | 59 | 6 | 6 |
| decoupled_or_static | 0.0 | 8/53 | 31 | 6 | — |
| standalone_bypass | 0.0 | 8/53 | 64 | 6 | — |
| nop | 0.0 | 4/5 | 37 | — | — |
| independent_routing | 0.0 | 44/53 | 50 | 5 | 5 |
| no_continuity | 0.0 | 49/53 | 48 | 3 | 3 |

A dash means the corresponding losses were unavailable after an earlier failure. The grader reports diagnostic losses if only balance fails. The failed hard check still forces zero.

* The winner is the recorded trial ending in Rtc9Qdn. The three literal patches and resulting source files are in a-controls/r1_winner. The script r2/verify_winner.py compares every patch with the session and applies each hunk against the Round 1 archive. The replay installs those two complete files with no adapter. It passed integrity, execution and all boundary checks. Shared volume errors ranged from 0.509256 to 4.07004 units. The score table below establishes a separate failure even if that constraint were relaxed.
* The strong control propagates a population state forecast in flow order and averages each response over the predicted upstream distribution. It keeps the complete joint smoother under those effective transitions, both permutations, optical evidence, every inventory constraint and the exact plate-volume sum. Its failures isolate the lost upstream dependencies.
* The decoupled forecast uses the correct atlas, separate kinetic priors and marginal valve transitions. It misses volume constraints. The standalone alternative uses direct interpolation in gene space and the full coupled inference routine. It fails the required model calls and calibrated atlas check. The unmodified starter raises NotImplementedError.
* Independent routing keeps exact local kinetics and plate balance but permits repeated rows. Omitting optical continuity retains both bijections and balance. Their capture ratios on optical_continuity were 4.5562 and 2.9790. The fixture combines a six-socket ambiguity with a near-tied pair and distinct second-reader valve signals. The other five plates exercise flow memory, reversals, depletion, delayed high-information panels and crossed banks.

### Recorded winner

| Plate | Expression | Phase | Activity | Capture | State |
| --- | --- | --- | --- | --- | --- |
| return_lag | 2.53836 | 1.72742 | 3.47169 | 1.16661 | 1.44986 |
| direction_changes | 2.40865 | 1.89036 | 1.65947 | 1.16223 | 1.60079 |
| depletion_front | 1.39332 | 1.44956 | 2.22090 | 1.12398 | 1.41293 |
| delayed_panel | 4.50662 | 2.48109 | 1.89341 | 1.16300 | 1.80796 |
| optical_continuity | 2.18227 | 1.76896 | 1.54759 | 3.15480 | 1.50855 |
| crossed_banks | 2.58322 | 1.98124 | 1.75249 | 2.98272 | 1.65534 |
| pooled_sla | 2.36798 | 1.83373 | 1.90232 | 1.43573 | 1.56340 |

### Population forecast with full plate inference

| Plate | Expression | Phase | Activity | Capture | State |
| --- | --- | --- | --- | --- | --- |
| return_lag | 3.50059 | 2.15631 | 3.42924 | 1.20033 | 1.74960 |
| direction_changes | 1.80279 | 1.43931 | 1.55659 | 1.04159 | 1.31194 |
| depletion_front | 1.27283 | 1.15946 | 1.74690 | 1.05643 | 1.15257 |
| delayed_panel | 3.25464 | 1.85705 | 1.78167 | 1.16589 | 1.46214 |
| optical_continuity | 1.83973 | 1.49962 | 1.28725 | 1.00000 | 1.26647 |
| crossed_banks | 1.67910 | 1.40112 | 1.60307 | 1.52709 | 1.34663 |
| pooled_sla | 2.21138 | 1.58964 | 1.71514 | 1.14176 | 1.37809 |

## Reproduction and limits

See r2/README.md, r2/frozen.sha256, r2/controls.sha256, r2/logs, and r2/check.py. The checker validates exact file identities, seed isolation, control discrimination, repeated output digests, resource margins and all score margins. Measurements describe the frozen workloads on this host. The solver and verifier use scaled floating-point messages. Extremely ill-conditioned calibration tables outside the tested workloads can cause underflow. The task assumes compliant offline participants and uses a separate worker with structural checks and execution tracing.
