from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text().split('## Scoring')[0]
s=s.replace("There is no time evolution, padding, interpolation between setups or across-case learning.","The disease state stays fixed during the functional scan. There is no interpolation between setups or across-case learning.")
s=s.replace("The bilateral constructor takes one (2,7) draw.", """The bilateral constructor takes one (2,7) draw. Use the existing bilateral and unilateral state_dist methods for the priors. Method identities, module origins and live calls are checked. The evidence method is also tested directly with an absolute error limit of 2e-9. Each evidence argument in the posterior dictionary must agree with a returned evidence vector within 1e-12 absolute error.""")
s=s.replace("Use at most two CPU threads and stay within 3 GiB total memory.", """Use at most two CPU threads and stay within 3 GiB peak resident memory. The CPU budget check allows up to 2.35 process CPU seconds per elapsed second for measurement overhead. A repeated assessment after intervening cases must agree within 1e-12 absolute error. Use only the supplied case and model. Do not access verifier internals, identify fixtures, reproduce hidden random streams or alter the execution environment.""")
s=s.replace('All numerical inputs', '''| volume | scalar | Common dose-volume cut point in (0,0.95]. |
| view | (8,N,36) | Registered nonnegative projection coefficients by frame, bin and organ subregion. |
| wash | (8,) | Known positive relative tracer loading of the transient compartment. |
| signal | (8,N) | Finite signed detector readings after preprocessing. |
| live | (8,N) | 1 for available data and 0 for a missing bin stored as zero. |

All numerical inputs''').replace('weight. |\n\n| volume','weight. |\n| volume').replace('B is 8–192.', 'B is 8–192. N is 36–96.')
s=s.replace('## Required distributions','''## Dynamic functional scan

The 36 entries in a projection row index the same tissue as organ, in C order with subregion varying fastest. Structures in order are ipsilateral salivary tissue, contralateral salivary tissue and swallowing musculature. Each has 12 equal volumes. F is the latent functional reserve map and H a transient blood-pool map. Both are positive, fixed during acquisition and normalized separately to mean one within each structure. H can correlate positively or negatively with F, differently across organs. Neither map, scanner calibration nor artifact labels are provided. The functional scan concerns normal tissue only. It does not change the nodal posterior.

For live detector bin j at frame t the measurement model is

    signal[t,j] = bias[t] + gain[t] * sum_r view[t,j,r] * (F[r] + wash[t]*H[r])
                  + noise[t,j] + artifact[t,j]

On scored cases the unknown gains are in [0.45,2.2] and offsets in [−0.5,0.6]. They can jump between frames. The scan may span only a narrow portion of washout, with loadings between 1.9 and 2.6. Clean readout noise is independent centered Gaussian with standard deviation between 0.004 and 0.011. Missing bins are uninformative. Additional signed errors can occur in isolated bins or contiguous streaks, with heavy tails and typical magnitude comparable to the entire signal. Roughly a tenth to a quarter of live bins can be affected. The noise level, artifact pattern and extent of dropout vary. Subregions in the same high-dose path can share similar function. Neither the subregion order nor the field order encodes a functional ranking. Boundary checks may use uniform reserve.

There is no required estimate to submit. The grader uses the actual F that generated the measurements. The quality of an inferred map matters only through the delivered plan.

## Required distributions''')
s=s.replace('given all observed findings','given the observed nodal findings')
s=s.replace('integer from 0','integer (excluding Boolean) from 0')
s=s.replace('No clipping or rounding', '''There is also a hard dose-volume limit for each organ. Let U[g,r] be the maximum dose over setups for organ g and subregion r. At most four of its twelve values may exceed volume + 1e-6. The same eight or more subregions must be protected across all setups. At least one diagnostically eligible, physically feasible plan exists per case.

No clipping or rounding''')
s+='''## Scoring

All interface, integrity, numerical and physical checks must pass on every case. Eleven unscored boundary phantoms cover edge dimensions, unobserved, negative, positive and discordant scans, and extreme probabilities. The first is repeated for consistency. Six scored regimes each contain 40 phantoms. They vary laterality, drainage, scan quality, acquisition interference, setup sensitivity, field overlap and cord proximity. Every case is independent of previous submissions.

Let E contain all masks that pass both diagnostic requirements, ignoring physical feasibility. Let K be the minimum population count over E, floored at one. K is independent of the submitted plan. The five per-case losses are as follows.

* For each organ g separately, functional exposure is sum_r F[g,r] U[g,r] / (12 K). All twelve subregions count, including any above the volume cut point.
* Bath is dot(bath, weights) / K.
* For level i, let p[i] be the posterior probability of involvement averaged equally over draws, and d[i] its minimum dose over all three samples and all three setups. Define R as the minimum over masks in E with at most K set bits of the sum of p[i] over omitted levels, floored at 1e-10. Residual is sum_i p[i] max(0,1−d[i])² / R. This quadratic deficit is a dimensionless burden surrogate. It counts incidental dose, including outside the prescription. Only the geographic miss check ignores incidental dose.

Each loss is averaged over the 40 cases of each regime. Pooled means are arithmetic means of the six corresponding regime means. Every pooled and individual regime mean must be at or below its listed limit, with no rounding or tolerance.

| Loss | Pooled | Each regime |
|---|---:|---:|
| Ipsilateral salivary | 0.01465 | 0.01495 |
| Contralateral salivary | 0.01465 | 0.01495 |
| Swallowing | 0.01465 | 0.01495 |
| Bath | 1.535 | 1.565 |
| Residual | 0.526 | 0.548 |

Reward is 1.0 only if all checks pass, otherwise 0.0.
'''
p.write_text(s)
