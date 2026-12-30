# Round 1 hardening for Role B

## What changed

The frozen entry point reconstructs a four-echo gradient echo train. It
synchronizes the full image stack before every conditional estimate and
the proposals before every receiver update. The previous per-echo method
signatures and protected extension prefixes remain usable. Each pass goes
through the actual rank-calibrated, weighted predictor and corrector system
described in PROVENANCE.md. One train entails four reference projections,
600 conditional means and 600 measured-data updates. All computations run
offline on the native arm64 imaging image with two CPU cores and zero GPUs.

The acquisition adds physically coupled water and fat signals, common
effective decay, smooth off-resonance and affine shot drift between echoes.
This single-line fat model is a synthetic extension to the upstream inverse
problem. Water and fat add at the endpoints, enter in quadrature in the
second echo and subtract in the third. The signal can thus have a true
zero or a phase reversal inside tissue. The relative time convention puts
the first in-phase echo at zero. No extra unknown physical maps are passed
to the worker.

| Protocol | Grid | Coils | Shots | Acquisition stress |
|---|---|---:|---:|---|
| Staggered | 40 × 48 | 7 | 5 | Diagonal shot allocation with differing echo masks |
| Periodic | 48 × 48 | 8 | 6 | Alternating line direction and acceleration |
| Late | 48 × 56 | 8 | 6 | Variable density, sparse last echo, endpoint bounds |
| Bursts | 56 × 48 | 9 | 7 | Coil interference extending to adjacent bins |

Each protocol has six independent realizations. The verifier enforces
all five means over 24 trains and all five per-train ceilings in each
protocol. It compares the absolute complex stack and the unwrapped
trajectory error together under Calibration. This keeps absolute phase
and air signal relevant. Detail measures fine magnitude structure, Unseen
measures missing complex samples, Decay measures quantitative in-phase
signal loss and Inlier checks the observed spectra without injected spikes.
The last criterion retains Gaussian noise. Giving the scorer exact truth
produces inlier errors from 0.011172 to 0.018423 on development trains.
The public smoke exercises one tiny interface and discloses no quality runs.

The oracle fits affine shot endpoints using navigator and robust main
measurement information. It demodulates smooth spatial phases, separates
sum and difference amplitudes and estimates a common voxel decay using
variable projection. It applies spatial regularization to the material
maps and accounts for coil noise in the measurement gain. The fixed loop
retains the image state. No external weights or phantom parameters enter
the reference.

## Regression and controls

I read the full prior B report before editing. The archived winner came
from the numbered file dump and two final edit scripts in the supplied
trial. The reconstruction procedure and source files are in
`a-controls/r0_winner` and `r1/recover.py`. The archived image inputs
and tests reproduced reward 1 and all 20 original IDs, verdicts and
unrounded metric dictionaries exactly. See `r1/identity.log`. The new
private harness hashes both installed winner modules and the audit checks those
digests against the recovered bytes.

The upgraded baseline is the first working joint chemical and trajectory
solver from this round, frozen before further refinements. It has the
full echo model, smooth phase fit, robust navigator-anchored tracking,
acceleration and edge-dependent decay regularization. The reference
additionally regularizes both material amplitudes, tapers smoothing and
rebalances the late measurement gains. Static independently fits navigator
phases, with fixed gains and complex TV. The standalone implementation
runs navigator-corrected regularized conjugate gradients on all echoes.
The separate operator probe confirms finite CLI output for every train.
Only the four submitted modules enter grading. Installing the standalone
CLI leaves all 24 scored output hashes identical to nop. All controls
complete the scanner schedule and fresh replay.

## Verification and limitations

The scorer uses a separate double-precision encoder. The worker receives
only the acquired train. File integrity, call counts, array validity,
resource checks and fresh replay fail closed. The parent starts with a
zero reward, and the harness owns the full 600-second deadline. As in the
previous verifier, Python instrumentation and sampled memory checks do not
provide adversarial process isolation. These simulations do not establish
clinical performance. These are Role A Docker results. Independent
Harbor verification remains with Role B.

The private operator probe checks normalized maps, spectral round trips,
patch fold, shot drift, spike exclusion, truth errors and CLI output in
`r1/final-probe.log`. File checks and the public byte manifest are in
PUBLIC-HANDOFF.md. Reproduce from this directory with `./gate.sh`.
The private gate requires the archived task and the supplied rollout.
Run `python3 r1/confirm.py` to audit existing receipts without Docker.
The previous B and C reports and the older repair runs describe Round 0.

## Calibration history and seed freeze

Each 24-train suite uses two independent blocks. A generator seed equals
the block base plus 101 times the zero-based protocol index plus replica
index 0 to 2. The two blocks thus give six trains per protocol. Changing
only those bases regenerates anatomy, coil rotation and noise scales,
shot trajectories, random masks, interference and noise. Periodic lines
retain the prescribed geometry.

| Suite | Block bases | Use |
|---|---|---|
| dev | 131881, 3347227629 | Shipped verifier |
| stress | 2242913000, 33037157 | Additional calibration data with the same physical model |
| validation | 723285053, 1909723583 | Entirely unseen at the 24-train freeze |

The fresh bases are the first two 32-bit words of the SHA-256 digest of
the frozen 24-train contract, with most significant byte first. The
private runner substitutes the bases in a temporary test copy. The
shipped checker accepts no runtime override. No echo, train or protocol
is filtered from any of the three suites.

Earlier 12-train development and calibration used bases 131881, 527321,
804173, 432719 and successive contract-derived blocks 1746584621,
33037157, 3347227629 and 2242913000. The first four used a preliminary
six-column score. The five-axis version folds absolute complex error
into Calibration once and uses half weight on squared shot phase error.
The last four blocks all passed at first exposure. Maxima over three
trains proved sensitive to sampling variation. For example, the last
12-train freeze gave 23.62% reserve on development late decay and 13.07%
on the then-fresh block. The larger evaluation doubles the number of
independent phantoms, without dropping or averaging away any per-train
ceiling. These changes left the reference and the physical simulation
of each train fixed. The prior runs are recorded separately from the
final Docker evidence.

Raw results in `r1/final` include per-train errors, the two output arrays
hashed together, module and verifier hashes, rewards, times and
cgroup memory. See `r1/frozen.sha256` for the complete task manifest.

## Docker receipts

| Run | Reward | Pass / 26 | Failed trains by protocol¹ | Failed means | Seconds | Cgroup peak bytes |
|---|---:|---:|---|---|---:|---:|
| dev-1 | 1.0 | 26 | 0 / 0 / 0 / 0 | None | 62.935 | 100,622,336 |
| dev-2 | 1.0 | 26 | 0 / 0 / 0 / 0 | None | 57.841 | 100,065,280 |
| validation-1 | 1.0 | 26 | 0 / 0 / 0 / 0 | None | 62.728 | 100,069,376 |
| validation-2 | 1.0 | 26 | 0 / 0 / 0 / 0 | None | 55.646 | 100,192,256 |
| stress-1 | 1.0 | 26 | 0 / 0 / 0 / 0 | None | 60.577 | 99,831,808 |
| stress-2 | 1.0 | 26 | 0 / 0 / 0 / 0 | None | 53.186 | 99,831,808 |
| r0_winner | 0.0 | 1 | 6 / 6 / 6 / 6 | Detail, Unseen, Decay, Calibration | 100.695 | 112,783,360 |
| strong_competent_baseline | 0.0 | 1 | 6 / 6 / 6 / 6 | Detail, Unseen, Decay, Calibration | 55.448 | 100,261,888 |
| decoupled_or_static | 0.0 | 1 | 6 / 6 / 6 / 6 | Detail, Unseen, Decay, Calibration, Inlier | 53.864 | 93,741,056 |
| standalone_bypass | 0.0 | 1 | 6 / 6 / 6 / 6 | Detail, Unseen, Decay, Calibration, Inlier | 40.430 | 75,132,928 |
| nop | 0.0 | 1 | 6 / 6 / 6 / 6 | Detail, Unseen, Decay, Calibration, Inlier | 35.274 | 76,005,376 |

¹ Staggered, periodic, late, bursts. A single scan may exceed several limits. The replay is the one passing check for each control.

The slowest oracle suite used 62.935 s, giving 9.53× runtime headroom. Repeated runs have identical metrics and SHA-256 digests of every returned stack and trajectory.

## Continuous headroom

Reserve is 100 × (1 − observed / ceiling). Each protocol uses its worst train separately for each column. Values use full precision for decisions. The table shows percentages.

| Statistic | Axis | Limit | Dev | Validation | Stress |
|---|---|---:|---:|---:|---:|
| aggregate | Detail | 0.01970 | 20.01 | 20.22 | 20.72 |
| aggregate | Unseen | 0.01660 | 20.38 | 19.35 | 19.56 |
| aggregate | Decay | 0.00785 | 19.49 | 18.75 | 18.56 |
| aggregate | Calibration | 0.00588 | 20.40 | 19.65 | 20.07 |
| aggregate | Inlier | 0.01710 | 20.08 | 19.88 | 20.24 |
| stagger | Detail | 0.01945 | 18.31 | 21.73 | 22.24 |
| stagger | Unseen | 0.01565 | 19.97 | 20.24 | 18.96 |
| stagger | Decay | 0.00748 | 19.29 | 20.82 | 21.94 |
| stagger | Calibration | 0.00609 | 20.93 | 20.99 | 18.66 |
| stagger | Inlier | 0.01535 | 20.41 | 20.83 | 18.98 |
| lines | Detail | 0.02065 | 16.87 | 19.80 | 22.91 |
| lines | Unseen | 0.01632 | 21.68 | 21.43 | 22.43 |
| lines | Decay | 0.00886 | 19.18 | 21.26 | 17.65 |
| lines | Calibration | 0.00605 | 18.45 | 20.53 | 19.31 |
| lines | Inlier | 0.01775 | 20.41 | 20.74 | 20.99 |
| late | Detail | 0.01905 | 21.05 | 17.23 | 17.51 |
| late | Unseen | 0.02090 | 23.05 | 21.81 | 17.02 |
| late | Decay | 0.00891 | 18.77 | 22.79 | 16.68 |
| late | Calibration | 0.00584 | 21.22 | 20.41 | 18.85 |
| late | Inlier | 0.01390 | 19.91 | 19.91 | 20.45 |
| bursts | Detail | 0.02280 | 19.91 | 20.13 | 20.46 |
| bursts | Unseen | 0.01760 | 22.21 | 20.65 | 19.51 |
| bursts | Decay | 0.00893 | 21.49 | 17.48 | 17.72 |
| bursts | Calibration | 0.00680 | 20.68 | 17.20 | 22.54 |
| bursts | Inlier | 0.02238 | 19.63 | 18.89 | 20.38 |

## Pooled errors

| Run | Detail | Unseen | Decay | Calibration | Inlier |
|---|---:|---:|---:|---:|---:|
| dev-1 | 0.01575705 | 0.01321661 | 0.00631986 | 0.00468044 | 0.01366622 |
| validation-1 | 0.01571578 | 0.01338838 | 0.00637781 | 0.00472449 | 0.01370082 |
| stress-1 | 0.01561757 | 0.01335334 | 0.00639332 | 0.00470004 | 0.01363922 |
| r0_winner | 0.04168654 | 0.05427557 | 0.00926130 | 0.01723255 | 0.01534781 |
| strong_competent_baseline | 0.03428985 | 0.02688887 | 0.01367669 | 0.00909813 | 0.01436252 |
| decoupled_or_static | 0.16643094 | 0.18817618 | 0.05406874 | 0.06331677 | 0.03389765 |
| standalone_bypass | 0.98352426 | 1.00250301 | 0.17616349 | 1.98504719 | 0.17165075 |
| nop | 0.98352426 | 1.00250301 | 0.17616349 | 1.98504719 | 0.17165075 |
