# Independent MRI registration verification

**Needs Role A repair.** The release check requires 15% margin on every continuous limit. The oracle reward uses the published limits themselves.

## Blind review and execution

All eight public SHA-256 digests matched. I found no paper identifiers, personal authors, upstream links, local usernames, hostnames, internal paths or mirrors. The MIT organization notice is intact. The authorized ARM64 imaging base defaults to root. The public contract and zero GPU reservation require CPU execution. No undocumented invalid-image behavior was graded.

I preserved the existing tests unread in `pre-B-tests/` and completed an independent verifier before opening the solution. After the first freeze, a diagnostic run exposed reversed half-flow signs in scan generation. I corrected the scan order, replaced the operator reference with explicit corner weights and restricted log access. The seeds and limits stayed fixed. All reported runs use the corrected freeze in `b-controls/frozen.sha256`. The post-freeze upstream check matched the supplied integrator to `TransMorph/models/TransMorph.py` at line 909.

## Hidden workloads

Two contrast settings each cover residual pose, anisotropic sampling, receive bias, elevated noise, focal signal change and phase ghosts. The pool gives each family one sixth of the weight. Every pair, operator check, resource check and pool gate is mandatory. The private check in `b-controls/check.py` confirmed all 12 true pulls reduce mean squared image error relative to identity while opposite pulls increase it. All 24 true fields gave zero self-error. It also tests collapsed and reflected maps, half ties and closed boundaries.

The verifier imports readable workspace code in fresh isolated processes as UID 65534. It checks trilinear pulls and weighted derivatives in both dtypes, both batches, boundary extension, input preservation and integration at 0, 3 and 7 steps. It observes transformer calls, repeats the first estimate and independently integrates both signs with SciPy. The parent checks all 11 determinant stencils across both interiors, 512 stratified landmarks per direction, the surface tail, transported Dice, log-volume, reference-corrected cycle and physical axial bending. It rejects malformed outputs, failed processes and timeouts. Memory uses sampled cgroup anonymous and shared pages plus a conservative parent and child peak RSS check. Process isolation and behavioral checks do not guarantee protection from hostile native code. A private direct matrix audit in `b-controls/stencils.py` reproduced the minimum determinant 0.4535528702683476 on a perturbed test grid.

## Native Harbor 0.28.0

| Agent | Reward | Verifier seconds | Peak bytes | Harbor exceptions |
|---|---:|---:|---:|---:|
| oracle | 0.0 | 82.122533 | 1199869952 | 0 |
| nop | 0.0 | 42.928076 | 1149329408 | 0 |

The 600 s timeout provides 7.306× the oracle verification time. Minimum oracle determinant across both maps and all stencils was 0.684610883402. Native results are in `synth/b-verify-jobs/bme-125-medicalimage-beyond-the-lumir-chal-{oracle,nop}`.

## Discrimination

| Candidate | Passed | Failed | Failed MRI pairs | Reward |
|---|---:|---:|---:|---:|
| oracle | 14 | 1 | 1/12 | 0.0 |
| nop | 1 | 14 | 12/12 | 0.0 |
| bypass | 1 | 14 | 12/12 | 0.0 |
| translation | 2 | 13 | 12/12 | 0.0 |
| strong | 2 | 13 | 12/12 | 0.0 |
| archived | 14 | 1 | 1/12 | 0.0 |
| regularized | 9 | 6 | 5/12 | 0.0 |

Passed pairs by family, out of two each.

| Candidate | Pose | Anisotropic | Bias | Noise | Focal | Ghost |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 2 | 2 | 2 | 2 | 2 | 1 |
| nop | 0 | 0 | 0 | 0 | 0 | 0 |
| bypass | 0 | 0 | 0 | 0 | 0 | 0 |
| translation | 0 | 0 | 0 | 0 | 0 | 0 |
| strong | 0 | 0 | 0 | 0 | 0 | 0 |
| archived | 2 | 2 | 2 | 2 | 2 | 1 |
| regularized | 1 | 1 | 1 | 1 | 2 | 1 |

The bypass supplies a standalone center-of-mass predictor and leaves the imported engine untouched. Translation repairs the sampler and estimates only a constant centroid displacement. Strong uses local contrast normalization, masks, three scales, symmetric midpoint warps, robust gradient forces and physical Gaussian regularization. Regularized increases final smoothing from 1.5 to 2.7 reference voxels. Archived replays the initial round-zero optimizer from `evidence/repair/initial/optimize.py`. This is an earlier oracle. No separate prior winning agent was identified.

## Numerical gates

Each case row gives the maximum for each solver, with its zero-based case index in parentheses. Margin is 100 × (1 − oracle / ceiling).

| Error | Gate | Oracle | Strong | Regularized | Archived | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|---:|---:|
| landmark | pool | 0.336349606086 | 0.530936482252 | 0.748507565115 | 0.354512909033 | 1.4 | 75.9750% |
| landmark | case | 0.393108963639 (3) | 0.750951396775 (3) | 1.04140036291 (3) | 0.454536454734 (11) | 1.74 | 77.4075% |
| surface | pool | 0.799658176892 | 1.78993850784 | 2.21387005267 | 1.00528405881 | 2.61 | 69.3618% |
| surface | case | 0.88645169953 (1) | 2.1300738677 (1) | 2.67945789575 (1) | 1.12199895046 (1) | 3.24 | 72.6404% |
| overlap | pool | 0.0507399785855 | 0.0559644716822 | 0.078585794462 | 0.0459652278641 | 0.125 | 59.4080% |
| overlap | case | 0.0769132582838 (0) | 0.0805938320534 (3) | 0.117486571657 (9) | 0.0655513778728 (6) | 0.15 | 48.7245% |
| volume | pool | 0.36551841282 | 0.659642738699 | 0.57120292232 | 0.426213335986 | 0.5 | 26.8963% |
| volume | case | 0.629082301656 (11) | 1.02350359542 (11) | 0.844525508559 (11) | 0.72518646796 (11) | 0.596 | -5.5507% |
| cycle | pool | 0.0038605636759 | 0.0101710919181 | 0.00507448751731 | 0.00364294350206 | 0.0225 | 82.8419% |
| cycle | case | 0.00603396565997 (1) | 0.0156984066163 (1) | 0.007286643946 (1) | 0.00562342561276 (1) | 0.0277 | 78.2167% |
| bending | pool | 0.601415185079 | 1.56425666121 | 0.851325272042 | 0.578828180535 | 0.86 | 30.0680% |
| bending | case | 0.897939352419 (11) | 2.28749206547 (11) | 1.17604601119 (6) | 0.848298560345 (11) | 0.93 | 3.4474% |

## Reproduction and repair

- ORACLE_FAILURE: Case 11 (phase ghost, seed 70644) volume error 0.6290823016558715 exceeds 0.596. Native Harbor oracle scored 0.0.
- ORACLE_HEADROOM: Case 6 bending 0.8334626385455327 exceeds the 15% guard of 0.7905 against 0.930.
- ORACLE_HEADROOM: volume case 11 measured 0.6290823016558715 against 0.596, leaving -5.550722% margin. The 15% guard requires <= 0.5066.
- ORACLE_HEADROOM: bending case 11 measured 0.8979393524187257 against 0.93, leaving 3.447381% margin. The 15% guard requires <= 0.7905.

Case 11 uses seed 70644, shape (42, 46, 40), spacing (4, 192/46, 4.1) mm and the second contrast setting. The moving scan adds a 10.5% ghost displaced 11 voxels along H. Inspect `cases[12].errors`. Volume fails even though mean landmark error is below 0.35 mm and every orientation check passes.

| Solver | Landmark | Surface | Overlap | Volume | Cycle | Bending |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 0.3433248076039258 | 0.832246390603875 | 0.036212711755010674 | 0.6290823016558715 | 0.004068480418831878 | 0.8979393524187257 |
| strong | 0.6056451005117744 | 1.7325430040233645 | 0.04712610623187402 | 1.023503595420626 | 0.010649484840508415 | 2.2874920654685775 |
| regularized | 0.6812000178306377 | 2.0900501101336215 | 0.05224381048525256 | 0.8445255085592476 | 0.004932301209520227 | 1.1695505193695779 |
| archived | 0.4545364547340488 | 1.1003989108191883 | 0.03815538364946164 | 0.7251864679603068 | 0.003804893829868384 | 0.8482985603452387 |

Case 6 uses seed 69779, shape (42, 50, 38), reversed contrast and residual pose. Reproduce by running the native oracle on this task, then inspect `cases[7].errors` in the trial verifier results. The matching measurements follow.

| Solver | Landmark | Surface | Overlap | Volume | Cycle | Bending |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 0.36037418510396335 | 0.8574791879548174 | 0.07618680012951934 | 0.43885021258337764 | 0.004233790936586496 | 0.8334626385455327 |
| strong | 0.4938013110368931 | 1.8962176255276249 | 0.07313137707467593 | 0.780144912199823 | 0.010152882336780307 | 2.0421453239754737 |
| regularized | 0.720197147053088 | 2.333289089125918 | 0.09825143270825709 | 0.6627727465552207 | 0.005517735634930828 | 1.176046011194412 |
| archived | 0.3819024293476789 | 1.0509202382598977 | 0.06555137787278004 | 0.5169896462844985 | 0.003960746471633828 | 0.7865452165980775 |

Keep the workloads fixed. Check the fine-texture update under ghosting and residual pose and check the effect on volume and bending together. For the private replays, build the environment with tag `bmebench-b-bme-125-medicalimage-beyond-the-lumir-chal:verify` from the repository root and invoke `bash authoring/bme-125-medicalimage-beyond-the-lumir-chal/b-controls/run.sh strong`, substituting bypass, translation, regularized or archived as needed. The scripts copy inputs into offline disposable containers. Detailed controls are in the corresponding `*-log/results.json` files.

A second offline run with 3 GiB memory and swap combined reproduced the oracle case records exactly, excluding the separate memory measurement. The earlier suite kept in `pre-B-tests/` also ran under a 3 GiB memory limit. The repaired oracle scored 1.0 there. Its prior success does not cover the new phase-ghost counterexample. See `b-controls/replay-log/` and `b-controls/original-log/`.