# Round 2 independent verification

## Scope and freeze

The public handoff hashes matched all 22 visible files. Inspection found no identifying source, account, host, mirror or private path. The image uses bmebench-base-physics-robotics:arm64 with default root and CPU execution. The upstream quadratic 3-D particle/grid transfers, finite arc and strand projections, history update and moment accumulation are on the execution path. No material ambiguity was found in the fixed panel contract.

I retained the fixed calibration recordings, maneuver inputs, schedules and target vectors. These inputs came from the supplied panel. I independently implemented the mechanics, recomputed the two reference trajectories for each record, and wrote the workload builder, observer and scoring code before opening the solution. The builder in b-controls/round2/panel.py drops the unused R and O labels. The reference code in reference/ eliminates nodal velocity, factors the 12-dimensional inertia and resistance system, and enumerates the eight limb and release states in the two-dimensional compliance system. All midpoint components matched the supplied panel exactly. The maximum absolute target difference was 0.00001335. The regenerated values are used throughout. No stochastic draws occur at grading time.

The initial process limit was applied before changing UID and Linux refused exec on this shared host. I discarded those results, moved the limit after the UID change, froze the corrected files in b-controls/round2/frozen.sha256 and repeated affected runs. No workload, scoring or physics changes followed the initial freeze.

## Coverage and isolation

The 103 mandatory checks comprise one integrity/build check, 12 full midpoint comparisons, 12 fit and replay execution checks, 72 individual metrics and six pooled means. The six durations each contribute 16 checks. Each duration uses the worse of its two specimens for each bound. All checks are required, with no partial reward.

A clean build collects three regular files and hashes the rest of the supplied workspace. The verifier installs a double precision balance observer, compiles unprivileged and runs each static executable in a fresh process rooted in a directory containing only that binary. It checks sizes, finiteness, binary schedules, parameter and phase boxes, determinant bounds, tensile complementarity, energy, final twist and nodal impulse residuals including fitting calls. The engine enforces particle position and volume bounds. Bad exits, malformed answers and timeouts fail closed. The contract defines no malformed Program behavior, so malformed Programs are excluded. The 30 s, 768 MiB and 2 MiB per stream invocation limits and the 160 s, 3072 MiB and 256 MiB file compilation limits are enforced. The subprocess deadline is 575 s and the shell timeout is 580 s.

The acquisition audit checked four records per calibration length, three per noise setting, delays from −2 to 2, complementary gap coverage, six markers per region, cyclic missing counts, wrapping, switch lengths, parameter shifts and physical program ranges. The table gives the two specimens per duration in order. Slack counts frames with at least one zero tension. Release counts strict payout increases.

| Frames | Relaxation time | Calibration frames | Slack frames | Release frames | End payout (mm) |
|---|---:|---|---|---|---|
| 36 | 0.24 | 48 / 52 | 14 / 3 | 4 / 22 | 0.01387270747 / 0.0614637599 |
| 44 | 0.38 | 48 / 52 | 7 / 4 | 8 / 19 | 0.02977243231 / 0.03640115003 |
| 53 | 0.55 | 48 / 56 | 4 / 29 | 22 / 8 | 0.08916137914 / 0.0363972678 |
| 62 | 0.73 | 48 / 56 | 22 / 1 | 23 / 34 | 0.1123101781 / 0.1576068323 |
| 71 | 0.92 | 52 / 56 | 43 / 22 | 30 / 35 | 0.2428359136 / 0.2403141413 |
| 80 | 1.12 | 52 / 56 | 37 / 23 | 34 / 45 | 0.2631641977 / 0.263635239 |

A separate private negative test (negative.py) ran the frozen invocation and validation functions against an abort, a NaN, a short fit, a 1 GiB allocation, an oversized stream and a sleeping process. The results are in negative.log.

## Discrimination and native execution

Harbor 0.28.0 used the shared Docker main container for oracle and nop. Both had zero Harbor exceptions. The other rows are offline two-CPU Docker controls limited to 3 GiB with cgroup peak bytes recorded. Reproduce them with b-controls/round2/run.sh bypass static strong beam round1 after building the prescribed verification tag from environment/. The native oracle cgroup peak observed during verification was 636329984 bytes. The native trials are under synth/b-verify-jobs in the task-specific oracle and nop jobs.

- oracle bme-124-iros-cressim-mpm-a-mater__NCiZqrg
- nop bme-124-iros-cressim-mpm-a-mater__GdWiav9

| Run | Pass | Fail | Failed durations | Failed pooled | Reward | Verify seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| oracle | 103 | 0 | 0 | 0 | 1.0 | 75.596364 | — |
| nop | 1 | 102 | 6 | 6 | 0.0 | 12.129245 | — |
| bypass | 1 | 102 | 6 | 6 | 0.0 | 8.643 | 125501440 |
| static | 25 | 78 | 6 | 6 | 0.0 | 27.003 | 675274752 |
| strong | 47 | 56 | 6 | 6 | 0.0 | 107.273 | 675139584 |
| beam | 25 | 78 | 6 | 6 | 0.0 | 78.77 | 675446784 |
| round1 | 25 | 78 | 6 | 6 | 0.0 | 75.072 | 642736128 |

The four required wrong controls are nop, bypass, static and strong. Beam and Round1 are additional historical regressions. The 600 s timeout provides 7.937× the native oracle verification interval. The starter trips the physics observer. The standalone bypass writes a correctly sized unloaded trace outside the simulator and fails the midpoint and fit protocol. Static solves the coupled mechanics with fixed midpoint parameters. Beam is the archived Round 1 winning reaction estimator with a 64-path bandwidth search and 12 robust Gauss–Newton iterations. Round1 is also a separate replay of the archived prior oracle from r2/oldcontrol. Strong extends Beam with nine nonlinear optical updates using within-frame marker differences, nearest-period residuals, annealed Cauchy weights and projection to the feasible signed clamp shifts. All three estimators exercise the full physics.

## Quantitative comparison

Each value is the maximum within a duration or the arithmetic mean across all specimens for pooled. Margin is 100 × (1 − oracle / ceiling). Full precision individual results are in the native verifier and private control results.json files.

| Gate | Axis | Oracle | Strong | Prior winner | Ceiling | Margin |
|---|---|---:|---:|---:|---:|---:|
| pooled | tissue | 0.0142301742279 | 0.0581606698619 | 0.0656935578634 | 0.0173 | 17.745% |
| pooled | interface | 0.00353977373234 | 0.0181896281352 | 0.0241244565691 | 0.00433 | 18.250% |
| pooled | linear | 0.000918964120377 | 0.00521794123829 | 0.00734001165905 | 0.00113 | 18.676% |
| pooled | moment | 0.000994021022428 | 0.00318159204481 | 0.00718744310573 | 0.00123 | 19.185% |
| pooled | marker | 0.00449254165101 | 0.0158220479323 | 0.0242052626986 | 0.0055 | 18.317% |
| pooled | deformation | 0.00719354028542 | 0.0269377176759 | 0.0380278782012 | 0.0088 | 18.255% |
| 36 | tissue | 0.0114545234193 | 0.0495779706552 | 0.0659708412297 | 0.0141 | 18.762% |
| 36 | interface | 0.00280740829623 | 0.0359825170798 | 0.0241662667359 | 0.0035 | 19.788% |
| 36 | linear | 0.000558042113141 | 0.0136477321028 | 0.00997398780722 | 0.0007 | 20.280% |
| 36 | moment | 0.000767894342914 | 0.00979308293892 | 0.00871627095792 | 0.00095 | 19.169% |
| 36 | marker | 0.00331137911802 | 0.0236491854966 | 0.0197836545197 | 0.0041 | 19.235% |
| 36 | deformation | 0.00598653959965 | 0.0345548641407 | 0.0305453434755 | 0.0074 | 19.101% |
| 44 | tissue | 0.0126814971887 | 0.121877492129 | 0.070466882604 | 0.0156 | 18.708% |
| 44 | interface | 0.00308344607437 | 0.0256906106636 | 0.0241918867202 | 0.00387 | 20.324% |
| 44 | linear | 0.00118830830151 | 0.00832364121981 | 0.00684886345851 | 0.00148 | 19.709% |
| 44 | moment | 0.00112995319227 | 0.00245045297373 | 0.00806054337256 | 0.00141 | 19.861% |
| 44 | marker | 0.00336871576671 | 0.018254710534 | 0.02552707229 | 0.00417 | 19.215% |
| 44 | deformation | 0.00527365055239 | 0.0382670857837 | 0.0392892264249 | 0.00655 | 19.486% |
| 53 | tissue | 0.0136359494632 | 0.0599193258828 | 0.0748754984409 | 0.017 | 19.789% |
| 53 | interface | 0.00338661986878 | 0.0316343234024 | 0.025873349889 | 0.00427 | 20.688% |
| 53 | linear | 0.000917346385793 | 0.0184020063481 | 0.00730669878894 | 0.00117 | 21.594% |
| 53 | moment | 0.000998863830746 | 0.00881573301214 | 0.00599845655825 | 0.00126 | 20.725% |
| 53 | marker | 0.00365965014737 | 0.0326217124912 | 0.0233689245217 | 0.0046 | 20.442% |
| 53 | deformation | 0.00540309226818 | 0.0394359825737 | 0.0386685785799 | 0.00685 | 21.123% |
| 62 | tissue | 0.0148366402447 | 0.0606280753649 | 0.0757321101388 | 0.0186 | 20.233% |
| 62 | interface | 0.00369791237656 | 0.00369737958384 | 0.0260398915167 | 0.00462 | 19.959% |
| 62 | linear | 0.000914809771142 | 0.000914670538255 | 0.00773790117192 | 0.00115 | 20.451% |
| 62 | moment | 0.00129871559032 | 0.00129873403664 | 0.00912046703993 | 0.00166 | 21.764% |
| 62 | marker | 0.00514584656387 | 0.00778252723535 | 0.0280176582072 | 0.00647 | 20.466% |
| 62 | deformation | 0.00745000606434 | 0.0185120398249 | 0.0452841964743 | 0.0093 | 19.892% |
| 71 | tissue | 0.0159726611676 | 0.0814452478089 | 0.0617290783177 | 0.02 | 20.137% |
| 71 | interface | 0.00399137356892 | 0.0341787207646 | 0.0243364615341 | 0.00499 | 20.013% |
| 71 | linear | 0.0017367562465 | 0.00899796842411 | 0.0101909796986 | 0.00218 | 20.332% |
| 71 | moment | 0.0015108354035 | 0.00274179099319 | 0.0110028839255 | 0.00194 | 22.122% |
| 71 | marker | 0.00681578749261 | 0.0275490208631 | 0.0269480937842 | 0.0085 | 19.814% |
| 71 | deformation | 0.0120220475641 | 0.0484249405723 | 0.0457483402428 | 0.015 | 19.853% |
| 80 | tissue | 0.0173290098847 | 0.0668058707656 | 0.0674283664023 | 0.0216 | 19.773% |
| 80 | interface | 0.00428791349118 | 0.0263985846492 | 0.0243823117695 | 0.00536 | 20.002% |
| 80 | linear | 0.00110942860176 | 0.00264279127098 | 0.0073931901145 | 0.0014 | 20.755% |
| 80 | moment | 0.00113856314514 | 0.00563628661323 | 0.00563025344852 | 0.00142 | 19.819% |
| 80 | marker | 0.00787818445499 | 0.0222290588571 | 0.0294889781635 | 0.00975 | 19.198% |
| 80 | deformation | 0.012322643565 | 0.0471387062298 | 0.0624455172198 | 0.0155 | 20.499% |

Binding margins span 17.745% to 22.122%. The largest midpoint tolerance fraction is 0.0
