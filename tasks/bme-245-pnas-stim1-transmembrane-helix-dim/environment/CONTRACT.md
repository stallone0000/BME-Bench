# Helix pair campaign

## Physical experiment

Each window is a reduced equilibrium simulation of two membrane helices. It describes approach and packing on a cylindrical grid. A window has a fixed membrane environment. Successive windows can change channel, barrier shape, pressure, packing contacts, rotational mobility, accessibility and shooting bias. Treat each separately. There is no time continuity between windows, history to carry, lookahead, or training phase across windows. All observations within the current window are available together.

Use zero-based indices. The full grid has N rows and M columns. Row i has dimensionless approach coordinate i/(N−1), increasing from separated A (row 0) to associated B (row N−1). Column j denotes a relative packing phase 2πj/M radians, with an arbitrary phase origin for each window. The last and first columns are neighbors, without a duplicated endpoint. Single moves change either index by one. There are no diagonal moves, radial wraps or off-grid sites. Each site has the same coordinate volume. Row-major site ID is iM+j. Interior arrays omit both boundary rows, so their row 0 corresponds to full row 1. No other padding applies.

The released time-homogeneous continuous-time jump process is connected, with positive bidirectional rates on all allowed edges and detailed balance at equilibrium. Boundaries have ordinary inward and lateral dynamics in this process. For first-passage launches only, stop on first arrival at either boundary. The true commitment p is the probability of hitting B before A. It equals 0 at A and 1 at B. The other target π is the equilibrium probability mass of the released process conditioned on the interior, normalized jointly across all interior sites.

Both the underlying free energy in thermal units and the local mobilities are unknown. They vary smoothly with approach and periodically with packing phase, with localized perturbations. The free energy includes packing contributions from matched side chains and collective contacts. Narrow interlocks and broad tilting motions need not produce the same response. Local mobility can differ appreciably along the two coordinates and vary with position even for comparable contact geometry. There is no supplied force law or universal distance threshold for commitment.

## Two acquisition protocols

Both inference targets refer to the released dynamics. In thermal units let F be the released free energy, so equilibrium mass is proportional to exp(−F). For neighbors a,b write the released rate as D_ab exp((F_a−F_b)/2), with unknown positive symmetric edge mobility D_ab in inverse ns.

Use x = 2i/(N−1)−1 and φ = 2πj/M. A residual restraint affects only the short runs. Their rates use the same mobilities with F replaced by F+U, where

    U = x (a + b x + c cos φ + d sin φ).

The signed coefficients are unknown, with |a|, |b| and √(c²+d²) each at most 1.5. Either sign of curvature can occur after partial bias compensation. In addition, jump logging can fail for individual source and direction combinations. Conditional on the window's loss map, each directed record independently has probability at most 0.20 of degraded capture. The probability can vary with position. A normal record has capture fraction 1. A degraded record has a hidden fraction in [0.04,0.32]. Fractions apply to jumps, leaving the observation times unchanged.

Long launches start after release. Before archiving, each pair consists of two independent launches. The archive can overrepresent or underrepresent splits. Conditional on a retained starting site, the probabilities of 0, 1 and 2 arrivals at B are proportional respectively to

    (1−p)²,   2 exp(L) p (1−p),   p²
    L = f + g x + h cos φ + k sin φ.

Here |f|, |g| and √(h²+k²) are each at most 1.8. All eight coefficients, the logging map and the underlying landscape can change abruptly from window to window. No coefficients, regime labels or unretained pairs are supplied. The new proposal will be used for released launches with complete recording.

## Observations passed to Surface.train_hook

* `cv` has shape (N,M,77), float64. Channels 0–36 are matched backbone distances for positions 206 through 242 in order. Channels 37–73 are matched side-chain distances in the same order, using the backbone site for a missing side chain. Channel 74 is the center distance. Each of these first 75 entries stores 1/(1+(d/1.7)^12) with d in nm. Channels 75 and 76 give the two unsigned tilt angles from the membrane normal in radians. These are coarse configurations, with an arbitrary common in-plane orientation.
* `exposure` has shape (N,M), float64, in ns. Each site has a controlled total observation time for local jumps, including boundary sites. The observation schedule is biased. Times are in [0,200] and do not measure equilibrium occupancy. At zero exposure there is no outgoing evidence.
* `counts` has shape (N,M,4), int64. Its last index orders destinations (i−1,j), (i+1,j), (i,j−1), (i,j+1), with the column convention above. Nonexistent radial edges always have count zero. Conditional on the exposures, short-run rates and capture fractions, the directed counts are independent Poisson observations with mean source exposure times short-run rate times capture fraction. Each local experiment restarts at its source after a jump. Zero counts at positive exposure are observations.
* `trainset` is the supplied TrainSet. Each row is a retained pair of first-passage launches at the same interior site. Column 0 of `trainset.descriptors` is the full integer-valued site ID stored as float64, followed by the 77 channels. `trainset.shot_results` is float64 with columns giving numbers reaching A and B respectively, summing to two. Retained pairs are independent of each other and of local counts given the sites, dynamics and acquisition parameters. Site choice is biased, with replacement. Repeated sites are distinct experiments. Order within a pair is immaterial. All row weights are one. A split is one arrival at each boundary.

The evaluation uses N=21, M=20 and 3,200 retained pairs per window. There are six acquisition regimes of 144 windows each. Three have positive archive intercept f and three negative. Each crosses the same six physical settings with 24 windows per setting. The settings consist of five individual physical stresses and one setting combining all five. A separate interface probe also uses N=9, M=8 and 48 pairs. The public smoke input only tests interfaces. The hidden dynamics, window order and scores are unavailable to the implementation.

## Integration

Only edit the text after the exact `# === EXTENSION ===` line in each of `core/rcmodel.py` and `core/selector.py`. Helpers and imports belong in these regions. The verifier checks the prefixes through the marker newline, `driver.py`, `core/__init__.py` and `core/trainset.py` byte for byte. It stages only these five Python files. Preserve the base classes, constructors and all supplied behavior above the markers. Implement the following hooks in their existing subclasses.

1. A fresh `Surface(states=('free','bound'))` receives `train_hook(self, trainset, cv, exposure, counts)` once. Return your normalized interior equilibrium mass estimate μ as a float64 array (N−2,M). Retain the state needed for prediction.
2. `Surface._log_prob(self, descriptors, batch_size)` returns finite float64 B log odds (K,1) for K interior rows with the same 78 columns as above. The driver queries all interior sites in row-major order with batch_size=None. Repeated and subset queries with batch_size=None must agree with the corresponding full results to absolute tolerance 1e−12. The fixed base class converts these to predicted probabilities u and also supplies its selection coordinate. Here the base class method named `q` returns log odds.
3. The driver constructs `Planner(model)` with the fitted surface. Its inherited selector computes the positive default bias vector. Implement `Planner.correction(self, trajectory, mass, bias)`. The trajectory is the same ordered interior descriptor matrix, mass is a copy of μ, and bias is a flat vector in trajectory order. Return a flat float64 vector of finite strictly positive multipliers of length (N−2)M. The submitted proposal s is bias times multiplier normalized by its global sum. A proposal is a distribution for a single starting site for both launches. Do not sample it.

Use only these observations and installed CPU libraries. Leave inputs and fixed methods intact. No other I/O, process inspection, external data, cross-window fitting, hardcoded window answers or changes to evaluation are allowed. Reuse of input-independent computations such as grid geometry is fine. Seed any randomness for deterministic results. Do not override inherited constructors, probability conversions or selector kernels. The supplied driver must call both hooks via the shown base-class path. Repeating a window after an intervening one must reproduce all three planes to absolute tolerance 1e−10. Evaluation runs offline with two CPU cores, peak child RSS at most 3 GiB, a 90 s interface probe, 510 s for the batch driver and a 600 s overall verifier timeout. The driver makes no use of standalone executables.

## Grading

All submitted values must be finite. At every interior site require 0 < u < 1, μ > 0 and s > 0. Both mass sums must differ from one by at most 1e−8 in absolute value. The driver checks the shapes above and returns three float64 planes (u, μ, s). Every scored window also has a restart budget. Each site i in the interior has stock w_i = 4 + number of retained pairs starting at i. Four snapshots are available from setup and each retained start contributes another. To limit reuse, the expected assignments per snapshot may be at most 2.5 times the stock-wide average. Require s_i ≤ 2.5 w_i / sum(w) + 1e−10 at every such site. The budget applies only to scored windows. Any invalid window, integration failure or timeout fails the task.

For a window let I be all interior sites. Define e = u−p on I and set e=0 on both boundary rows. Let E contain each unordered radial edge once, including edges to the boundaries, and each unordered periodic column edge once in each interior row. Thus |E|=(2N−3)M. Define the true reactive ensemble ρ on I by normalizing π p (1−p) to sum to one. All sums below are over I unless otherwise specified.

For a distribution v define C(v) = sum(v (p−0.5)²). Let C* be the minimum of C(v) over nonnegative v of total mass one with v_i ≤ 2.5 w_i / sum(w). The reference minimum allows zeros and uses no tolerance. Equal-cost sites are interchangeable because only the optimum value enters the score. Split regret is half the shortfall in expected split probability against that best feasible allocation, clipped at zero for numerical tolerance.

| Loss | Squared contribution of one window |
|---|---|
| Commitment | sum(e²) / size(I) |
| Neighbor differences | sum over {a,b} in E of (e_a−e_b)² / size(E) |
| Equilibrium | 0.5 sum((√μ−√π)²) |
| Split regret | max(0, C(s)−C*) |
| Reactive coverage | 0.5 sum((√s−√ρ)²) |

For each loss take the square root of the arithmetic mean of its squared contributions over the indicated windows. Apply the following maxima to all 864 windows together, then separately to each of the six acquisition regimes and each of the six physical groups. The first five physical groups each include all 144 windows with that single stress and all 144 with combined stress. The combined group contains only the 144 windows with all five stresses. No window occurs twice within any one score. Regimes of the same sign share limits but are scored separately. Individual 24-window intersections have no additional threshold.

| Group | Commitment | Neighbor differences | Equilibrium | Split regret | Reactive coverage |
|---|---:|---:|---:|---:|---:|
| Pooled | 0.0134 | 0.00294 | 0.0489 | 0.249 | 0.262 |
| Each acquisition with f > 0 | 0.0147 | 0.003 | 0.0495 | 0.254 | 0.262 |
| Each acquisition with f < 0 | 0.01225 | 0.00281 | 0.0475 | 0.254 | 0.262 |
| Narrow barrier | 0.0134 | 0.003 | 0.0485 | 0.254 | 0.245 |
| Competing channels | 0.0134 | 0.00295 | 0.0485 | 0.252 | 0.26 |
| Anisotropic diffusion | 0.0134 | 0.00295 | 0.0485 | 0.252 | 0.26 |
| Sparse exposure | 0.0134 | 0.00295 | 0.0485 | 0.252 | 0.26 |
| Off-center shooting | 0.0135 | 0.00296 | 0.0485 | 0.248 | 0.258 |
| Combined stress | 0.0135 | 0.00305 | 0.0485 | 0.25 | 0.25 |

All windows have equal weight. Neighbor differences are unscaled edge increments. Reactive coverage penalizes a proposal that collapses onto only a few high-yield points. Scores use exact hidden-process probabilities up to float64 numerical solution error, with no resampled endpoints. Limits are inclusive, with no rounding before comparison. Reward is 1.0 only if every pooled and per-group limit and every hard condition passes, otherwise 0.0.
