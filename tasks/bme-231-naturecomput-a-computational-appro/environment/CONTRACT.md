# Cortical perturbation under finite receptor modulation

## Submission and execution

A fresh Python process imports column, then network, and calls `theta = column.identify(batch)` followed by `out = network.replay(batch, theta)`. Submit only those two regular, non-symlink Python files, each 1 to 524288 bytes. Preserve the first 2660 bytes of column.py through the final statement of advance, excluding its trailing newline. Keep the supplied operator and its dependencies intact. Both functions must use column.advance for the actual dynamics. Helpers may follow the fixed section. Treat the input dictionary and its arrays and the theta passed to replay as read-only. Return plain finite float64 NumPy arrays. Keep stdout empty. Diagnostics may use stderr.

Computation is deterministic, offline, unprivileged and limited to two CPU threads. The solver session allows 3600 seconds. Container storage is 8192 MiB. Use only the two submitted files and installed packages. No subprocesses, network, external data, grader access or instrumentation changes. Each worker must finish in 540 seconds for the scored cohort, 60 seconds for each operator probe and 90 seconds for each boundary probe, including import and array I/O. The entire verifier has 600 seconds. At main worker completion the sum of its reported peak RSS and the grader parent's peak RSS so far must be below 3072 MiB. The container has 4096 MiB.

## Batch

The main cohort has B = 512 independent virtual subjects, four regimes of 128 each. N = 68 regions, R = 3 consecutive conditioning epochs, M = 16 frames per epoch, K = 9 spatial modes and L = 120 connected steps. The smaller unscored numerical probes use B = 4, N = 8, R = 3, M = 7, K = 3, L = 19. Smoke uses still smaller arrays for shape checks. N is divisible by four. Indices start at zero. Each array is float64 except int64 lag.

| Key | Axes | Meaning |
|---|---|---|
| mean, spread | B,4 each | parameter centre and positive half-range |
| basis | B,N,K | spatial loadings, unit row norms |
| nugget | scalar array | residual standard deviation fraction q in (0,1) |
| dose | B,R | nonnegative ligand additions, row sum at most one |
| initial | B,N,R,3 | conditioning boundary settings |
| drive | B,N,R,2M | additional conditioning input in Hz |
| use, recovery | B,N each | release coefficient in (0,1) and positive recovery time in ms |
| sensor, color | B,N,R,2,2 each | nonsingular signal and noise matrices |
| leak | B,N,R,M | partner fraction in [0,1] |
| drift | B | positive baseline variability |
| obs | B,N,R,M,2 | readings by detector with missing pairs |
| start | B,N,3 | reconnection boundary settings |
| weight, lag | B,N,N each | tract weight and positive integer delay in ticks, target then source |
| sham, probe | B,N,L each | additional arm input in Hz, including any stimuli |

### Anatomical and acquisition coordinates

The preparation uses four-site bundles. Each consecutive block of four anatomical regions has identical initial, drive, use and recovery within that subject. All other settings can vary. Spatial modes may have nearly cancelling loadings within each bundle. Only the individual row norms of basis are fixed by the interface. The recording head has four source ports per bundle. Their correspondence to those four regions is unrecorded. For each subject and bundle independently, a uniform random permutation π maps **port to region** within that block, fixed across all epochs and independent of the fields, settings and noise. Every site occurs once. There is no port mapping between bundles.

The arrays sensor, color, leak and obs use **detector order**, with the detector numbered like its primary port. All other regional axes, including both axes of each tract matrix, the rows of basis and both returned arrays, use **anatomical order**. No correspondence array is requested or scored. Reconnection uses anatomical coordinates throughout.

Return theta of shape (B,N,4) in order excitatory decay time (ms), unmodulated inhibitory decay time (ms), adaptation increment (pA per spike), tonic input (Hz). Each component must be within mean ± spread with 1e-12 absolute rounding allowance. The fields are constant across epochs and arms. There is also an unknown source sensitivity g, constant across epochs, which affects readings only and is not returned.

For each subject there are five independent zero-mean Gaussian spatial vectors z_j with common covariance `(1-q²) basis basisᵀ + q² I`. True fields j = 0 through 3 equal `mean_j + spread_j tanh(0.7 z_j)`. Sensitivity is `g = 1 + 0.20 tanh(0.7 z_4)`. These draws are conditional on the supplied settings, independent across subjects. The spatial average need not equal the population centre.

## State and timing

State triples are excitatory E and inhibitory I rates in Hz and adaptation W in pA. The supplied advance is the exact simultaneous 2.5 ms column step including tonic drive, rectification, spontaneous activity, local recurrence and unit conversions. Each region also has a conserved resource split into available X, active Y and depleted D = 1 − X − Y. All three fractions are nonnegative and sum to one. These fractions and W carry history across boundaries.

At the beginning of epoch 0 set (E,I,W) to initial for that epoch and (X,Y,D) to (1,0,0). At **each subsequent epoch** use that epoch's initial triple (e,i,w) to set (E,I,W) to (e,i,0.82 W_previous + 0.18 w), retaining all resource fractions unchanged. At **reconnection** apply exactly the same boundary rule once using start and the final conditioning state. There are no intervening steps.

### Finite ligand bath

A well-mixed bath couples all N regions of one subject even during conditioning. Regional receptor populations have equal capacity. Each region has reversibly bound fraction H and irreversibly trapped fraction T. The vacant fraction is 1−H−T. C is the amount of free ligand divided by total site capacity, one scalar per subject. Start with C = H = T = 0. At the start of **every** epoch including zero add that epoch’s dose to C before the first step. No other boluses, washout or resets occur. At reconnection copy all inventories into each arm. The two baths thereafter evolve separately.

At every tick compute the following simultaneous changes. I is the pre-step inhibitory rate in Hz. The factor 0.009 has units of seconds. The mean is over the N regions of that subject and arm, with equal weights.

```
capture_n = C (1 − H_n − T_n) (1 − exp(−0.009 I_n))
detach_n  = 0.016 H_n
lock_n    = 0.009 H_n
C'        = C + mean(detach − capture)
H'_n      = H_n + capture_n − detach_n − lock_n
T'_n      = T_n + lock_n
```

The three site fractions are nonnegative and sum to one. T cannot decrease. Free ligand is nonnegative and C + mean(H + T) equals cumulative dose. In the local step below regional_parameters equals the corresponding theta row with **1.15 (H + T) ms added to its inhibitory decay time** using pre-step occupancy. This effective decay time need not lie within the unmodulated bounds. All other entries are unchanged. No ligand term is added to the drive. Pool conservation is part of the forward model. The reference checks its own pool balances and nonnegativity to 1e-12. The submitted trajectory is checked by componentwise reconstruction as specified below.

### Local and resource updates

For every conditioning and connected tick use only pre-step values on the right hand side. With additional input u defined below, the full step is

```
(E', I', W') = advance((E,I,W), regional_parameters, u − 0.12 (1−X) E)
released = X (1 − exp(−0.0025 use E))
cleared  = Y (1 − exp(−2.5 / 12))
refilled = D (1 − exp(−2.5 / recovery))
X' = X − released + refilled
Y' = Y + released − cleared
D' = D + cleared − refilled
```

The subtraction represents a loss of recurrent excitation. Only advance rectifies the net external drive. Conditioning has no axonal tracts and u equals drive at that tick. Each epoch runs through ticks 0 to 2M−1 even when recordings are missing. Frame m observes the state immediately **after** tick 2m+1.

## Recording law

The signal vector of source n at a frame is `s_n = g_n (ln(1+E_n), ln(1+I_n))ᵀ`. Adjacent **port** pairs (0,1), (2,3), … share sensitivity footprints. Write p for the partner of port a, f for detector a’s leak at that frame. The two readings at detector a equal

`sensor_a ((1−f) s_{π(a)} + f s_{π(p)}) + color_a error_a`.

Use both sources at the same subject, epoch and frame. Matrix rows index outputs. Partner fractions can differ and vary over time. No invertibility of the spatial mixture is guaranteed. For each detector, epoch and noise component independently,

`error_m = intercept + slope (2m/(M−1) − 1) + innovation_m`.

Intercept and slope are independent zero-mean Gaussians of standard deviations 1.6 drift and 0.95 drift. Innovations are independent zero-mean Gaussian draws with standard deviation 1 with probability 0.945 and 10 otherwise. These errors are independent of the fields, acquisition settings and missingness. Both readings are NaN on missing frames. Gaps may span an entire epoch at a detector and convey no signal information. There is no other filtering, clipping or timing offset.

## Connected response

Return out of shape (B,N,2,L,3), arms sham then probe, component order E,I,W. Both arms begin at the same reconnection state and evolve separately. At tick k use the current arm's supplied input at k plus

`sum over sources s of weight[target,s] X_s(t) E_s(t), where t = max(0, k − lag[target,s])`.

Tick zero is the state just after the reconnection boundary, before any connected update. X and E are both sampled at emission. The weights include gain, are nonnegative and have zero diagonal. A region may be disconnected and delays may exceed L. No additional drive, interpolation or long-range I or W input applies. Output index k contains the triple **after** tick k. All entries must be nonnegative. The grader reconstructs the entire conditioning train and both arms from the submitted theta. Every output component must match within `2e-7 (1 + abs(reference))` in its public unit.

## Mandatory probes

In every run the grader counts at least one call to column.advance in identify and at least L calls in replay. It wraps the operator after importing column and before importing network. One probe repeats the same input with 0.08 Hz added internally to the drive argument at every advance call, in both stages. The maximum absolute change in theta across runs must exceed 0.005 in native units. The shifted run must match the shifted replay within the usual tolerance and differ by more than 0.001 in at least one entry from an unshifted replay with that same shifted estimate.

A second probe repeats in fresh processes. Maximum absolute differences in theta and out must each be at most 1e-12. Identical arm inputs must yield identical responses to 1e-12. The ordinary reconstruction tolerance applies. Both probes require valid interfaces and can include fully missing sweeps, strong and weak drift, rectified drives, disconnected regions, zero dose, a full bolus in the last epoch and short or long delays. They carry no estimation loss.

## Binary score

All preceding checks and all 25 inclusive loss ceilings must pass for reward 1.0. Otherwise reward is 0.0. Truth uses the hidden regional fields through the entire protocol. Average each loss over all subjects and regions of the specified regime and all additional axes indicated. Pool by the unweighted mean of the four regime losses. Comparisons use unrounded values.

* For field j use `asinh(abs(theta_j − true_j) / (0.10 spread_j))`. Decay averages both decay fields equally. Adaptation and tonic each use their own field.
* Let d equal ln(1 + submitted rate) minus ln(1 + true rate) at matching indices. Population averages `asinh(abs(d)/0.015)` over both arms, all steps and both rate channels.
* Evoked averages `asinh(abs(d_probe − d_sham)/0.0005)` over both rate channels and steps 12 through L−1 inclusive. W is subject to reconstruction only.

| Regime in batch order | Decay | Adaptation | Tonic | Population | Evoked |
|---|---:|---:|---:|---:|---:|
| Rest | 0.393 | 0.436 | 0.388 | 0.756 | 1.187 |
| Elevated adaptation | 0.375 | 0.489 | 0.369 | 0.425 | 0.600 |
| Prolonged inhibition | 0.425 | 0.538 | 0.440 | 0.723 | 0.990 |
| Fast excitation | 0.391 | 0.449 | 0.402 | 0.668 | 1.115 |
| Pooled | 0.389 | 0.470 | 0.393 | 0.632 | 0.956 |
