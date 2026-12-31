from pathlib import Path
p=Path('environment/CONTRACT.md')
s=(Path('../../easy-pool')/(Path.cwd().name+'__round-1')/p).read_text()
s=s.replace('All observations at index l refer to the same state including all navigator echoes. No slice interpolation, acquisition delay, missing time offsets or motion during an echo train is implied.', 'A shot has one pose. Navigator, pilot and imaging excitation share that pose. Their field and phase terms differ as specified below. Within a shot, the imaging field itself is static while its accrued phase changes across readout samples.')
s=s.replace('Low-flip complex coil pilot on the same object grid as nav.', 'Packed pair of folded complex coil echoes, defined below.').replace('| te | scalar | Imaging echo time, positive and at most 0.05. |','''| delay | L | Pilot echo separation in seconds, 0.016–0.021. |
| te | scalar | Imaging time at the central readout sample, 0.012–0.033 seconds. |
| dwell | L | Time per imaging readout step in seconds, 0.00015–0.00026. |
| beta | L | Known complex readout noise correlation at positive lag one, magnitude ≤0.75. |''')
s=s.replace('The field F is in [−65,65] Hz. Its smooth low-order background can have local susceptibility lobes superimposed.','''The imaging field F is in [−65,65] Hz. Offsets and gradients can jump independently between shots. Smooth curvature and localized susceptibility lobes tend to persist within a scan, with possible amplitude changes. There is no exact temporal model. The navigator alone also sees a transient affine frequency shift B per shot with intercept magnitude ≤8 Hz and x and y slopes each of magnitude ≤14 Hz/FOV.''').replace('times[e] F +','times[e] (F+B) +').replace('It affects only odd navigator echoes and is absent from imaging.', 'This same P acts on odd navigator echoes and on the second pilot echo. Neither P nor B acts during imaging.')
s=s[:s.index('A separate pilot measures')]+'''The independent pilot uses these same gains and the imaging field. It has two echoes with complementary phase encodes and a known folding convention. Let m=N/2, H=m/2. For 0≤p<H, 0≤q<m, let r₀ and r₁ denote full-grid (row,column) indices (2p,2q) and (2(p+H),2q). Suppress shot index l. At these two sites define

`A[c,r] = G[c] moving[c,r] u[r]`

`D[c,r] = A[c,r] exp(−d_p[r] delay + i (P[r] + 2π delay F[r]))`.

The first echo has unknown complex magnetization u, common across channels, with arbitrary phase and tissue-dependent magnitude. The second has local decay rate d_p of 6–17 per second. After phase demodulation the two noiseless packed rows are

`pilot[c,p,q] = A[c,r₀] + A[c,r₁]`

`pilot[c,p+H,q] = D[c,r₀] − D[c,r₁]`.

There is no further fold scaling or phase factor. Independent circular complex Gaussian pilot noise of RMS magnitude 0.025–0.033 and sporadic independent circular Gaussian impulses (RMS magnitude 0.32 when present) act on individual **packed** measurements. Each absent packed echo site has all channels zero. The two echo masks may differ.

'''+s[s.index('Missing data are exactly zero.'):]
s=s.replace(' A missing pilot site has all channels zero.', '').replace('Hidden scans vary field excursions, drift and sudden changes in receiver response, continuous and abrupt pose changes, anatomy, echo time, trajectory, outliers, missing data and noise coupling.', '''Regimes emphasize periodic pose and frequency drift (Respiratory), abrupt changes of pose (Reposition), focal field curvature (Susceptibility), longer imaging times (LateEcho), strong interchannel correlation (Coupling), or more missing and corrupted calibration samples (Intermittent). Scans also vary anatomy, channel response, trajectory, timing, noise and field excursion.''')
s=s.replace('The noiseless interface example uses neutral settings.', 'The noiseless interface example uses neutral settings, including no decay and a shorter imaging time. Numerical ranges and sampling patterns describe graded scans only.')
s=s.replace('at frequency k in shot l and channel c is','at frequency k for readout sample i in shot l and channel c uses t[i,l] = te + (i−N/2) dwell[l]. Its value is').replace('te F[l,r]','t[i,l] F[l,r]').replace('It is zero-mean circular complex Gaussian, independent across shots and acquired indices, with E[n nᴴ] = sigma² cov for the channel column vector.', '''It is stationary zero-mean circular complex Gaussian within each readout and independent across shots. Write K_l(h,h′) = beta[l]^(h−h′) when h≥h′ (diagonal one), and K_l(h,h′) = conj(K_l(h′,h)) otherwise. For channel column vectors in one shot, E[n_h n_h′ᴴ] = sigma² K_l(h,h′) cov.''')
s=s.replace('sum_h trace(B_h cov B_hᴴ)', 'sum_{h,h′} K_l(h,h′) trace(B_h cov B_h′ᴴ)').replace('≤4. This is a local noise bound after accounting for correlation between duplicate taps.', '≤1.10. This bound includes the correlation between different acquired samples and the exact reuse of clipped edge samples. The real part is floored at zero before taking the square root to remove roundoff.')
s=s.replace('| Image | e(R(Z),R(T)) |','| Ghost | ‖(R(Z)−R(T))[outside M]‖₂ / ‖R(T)‖₂, excess exterior signal relative to the entire target image |').replace('| Multicoil | Image |','| Multicoil | Ghost |')
s=s.replace('The probe has 60 s.', 'The independent probe has 60 s, checks both output shapes, numeric kinds, finiteness and absolute bounds, and tests the estimate call and agreement. The local gain test and scores use the worker outputs.').replace('on the first request.', 'on the first request, measured from dispatch to the worker acknowledgment.')
p.write_text(s)
