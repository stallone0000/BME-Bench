from pathlib import Path
p=Path('environment/CONTRACT.md')
s=(Path('../../easy-pool')/(Path.cwd().name+'__round-1')/p).read_text()
def section(a,b,c):
    global s
    i=s.index(a)
    s=s[:i]+c+s[s.index(b,i):]
s=s.replace('# Causal masked multi-echo volume reconstruction','# Zero-lookahead multi-echo reconstruction with spin history')
section('All 336','Inputs to the method','''Keep exactly one definition of the decoder and each fixed method. Per clip the fixed path makes three calls to `WindowBlock.restore`, four to `Volume.unpatch`, and one to `Volume.forward_decoder`. Do not change the packet or `y`, including missing values. Reordering clips or rerunning the same input must change no output entry by more than `1e-12`. Use only the supplied inputs and installed offline CPU stack. The complete evaluation including generation and scoring has a 1200 s budget on two CPUs. The single-process decoder must stay within 3072 MiB peak resident memory. The evaluation includes runtime and order probes, causality probes, boundary checks and the scored suite. There is no speed score.

''')
section('## Strict fixed-lag','## Packet contents','''## Zero lookahead

At reference frame `t`, both fields are final. They can depend on the spatial shape, static calibration, and frames `0..t` only. The time-indexed inputs are the restored readings and their availability, `delta`, `nav_drift`, `design`, `drift`, `flip`, `rf` and `mix`. All other packet fields are static except for the total length and the transport representation (`tokens`, `shift`). Length, padding, offsets and packing convey no admissible information about future frames. This is a functional streaming constraint even though the runner presents a whole clip.

For any two inputs with identical static calibration and identical time-indexed inputs through `t`, every output entry through `t` must agree within absolute tolerance `1e-10`. This includes changing any combination of later values and masks, repacking with different valid shifts, and truncating to any valid prefix of length at least `t+1`. It applies from frame zero, including gaps and the last frame.

''')
s=s.replace('| delta |','''| t1 | W | Effective longitudinal relaxation time in seconds for each reference plane, 1 to 2.5 |
| flip | W,T | Nominal scanner excitation profile in radians, 0.6 to 1.1 |
| rf | U,T | Dimensionless transmit calibration regressors |
| mix | E,T | Nominal leakage logits before calibration |
| delta |''')
s=s.replace('The roll is cyclic','Each shift coordinate is a nonnegative integer strictly below its window size. The roll is cyclic')
s=s.replace('Coverage varies with signal redundancy in local spatial and temporal neighborhoods.', 'Coverage varies with signal redundancy in local spatial and trailing temporal neighborhoods. The mask is part of the observation. No inverse probability correction is required.')
s=s.replace('### Latent functional fields','''The physical model below defines the synthetic acquisition. All Gaussian innovations and calibration draws are mutually independent before the stated transformations. Motion, protocol settings, missingness, and corruptions have no assumed parametric law beyond the stated properties. All calibration coefficients drawn once per clip are shared across all acquisition epochs of that clip.

### Latent functional fields''')
s=s.replace('### Warped backward','''### Excitation history in moving tissue

Use the following effective spoiled excitation model. One frame corresponds to one excitation and recovery per plane. Recovery intervals are exactly `tr` even when motion changes the slice address. Slice timing affects the functional signal only. Both the RF profile and the slice leakage settings may change abruptly. Motion is constant during a frame. No pulse is skipped on account of censoring, missing frames, or failed readouts.

Let `I(f,u)` denote one-dimensional linear interpolation on integer plane centers after clamping `u` to `[0,W-1]`. For reference plane `q`, define the decay `E_q`, the steady-state fraction `m0[q]`, and the pre-pulse magnetization fraction `m[q,t]`. The baseline flip angle is `a0 = 0.85` radians. A clip-fixed unknown vector `b[U]` has independent standard normal entries. With `d = delta_true[t,2]`, the model is

    E_q = exp(-tr / t1[q])
    m0[q] = (1 - E_q) / (1 - E_q * cos(a0))
    m[q,0] = m0[q]
    g[t] = 1 + 0.12 * tanh(sum_u b[u] * rf[u,t])
    a[q,t] = g[t] * I(flip[:,t], q - d)
    R[q,t] = 100 * ln(m[q,t] * sin(a[q,t]) / (m0[q] * sin(a0)))
    m[q,t+1] = 1 - E_q + E_q * m[q,t] * cos(a[q,t])
    S[z,t] = I(R[:,t], z + d)

Thus `0 < m <= 1`. The scanner-plane term `S` is common to all echoes, with no temporal interpolation. Neither `S` nor its history belongs in the requested fields.

### Warped backward''')
section('and the full clean scanner','A nominal scanner reading','''where the lead `timing[z]` uses the **scanner** slice for both spatial samples, even when the shifted reference slice lies between planes.

### Simultaneous slices and receiver

Each voxel `v=(i,j,z)` has a partner

    P(v) = (i, (j + H/2) mod H, (z + W/2) mod W).

This half-field shift is a readout alias only. Paired scanner slices have equal timing. The three independent unknown standard normal calibration offsets `h[e]` are fixed for the clip. The leakage fraction is the same in both directions for a given echo and frame. Before drift and noise the source intensity `D_e`, received intensity `Y_e` and log reading `C` are

    l[e,t] = 0.35 / (1 + exp(-mix[e,t] - 0.55 * h[e]))
    D_e(v,t) = J[e,v,t] * exp((S_e(A0)[v,t] + S[z,t] + F[e,v,t]) / 100)
    Y_e(v,t) = (1 - l[e,t]) * D_e(v,t) + l[e,t] * D_e(P(v),t)
    C[e,v,t] = 100 * ln(Y_e(v,t)) - A0[v].

The partner uses its own warp, determinant, slice and functional sample. Both intensities exist before masking. The two received intensities sum to the two source intensities. The subtracted baseline is the unmixed anatomy at the output scanner index. The Jacobian and pulse bounds and paired intensity conservation are properties of the acquisition. Only the two functional fields are returned.

''')
s=s.replace('strict `L = 2` causality','zero-lookahead').replace('This excludes drift, noise, and corruption on both sides.', 'This uses the pre-leakage functional signal only, excluding anatomy, Jacobian, pulse history, drift, noise and corruption.')
section('Each of 12 acquisition regimes','Reward is','''There are six acquisition regimes with 64 scored clips each, equally divided between two spatial and temporal cohorts. The regimes emphasize excitation changes, slice leakage, motion with unreliable navigation, receiver and readout artifacts, packet loss, and combined stress. Every regime can include all of these effects. The regime score in each column is the arithmetic mean of the 64 per-clip errors. The pooled score is the arithmetic mean of the six regime scores. Every column must meet both its pooled ceiling and its ceiling in **each** regime. Compare unrounded scores with inclusive limits. Boundary and causality probes count only toward the interface, resource, integrity, span, determinism and causality requirements. They can include minimum and maximum sizes, unequal dimensions, shifted partial windows, a fully absent stream, or altered future data within the interface.

| Scope | BOLD | Amplitude | Temporal | Connectivity | Echo | Peak-frame |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | POOLED |
| Every regime | REGIME |

''')
p.write_text(s)
