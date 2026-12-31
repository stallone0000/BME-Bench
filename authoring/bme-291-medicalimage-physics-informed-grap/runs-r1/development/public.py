from pathlib import Path
p=Path("environment/CONTRACT.md")
s=Path("../../easy-pool/"+Path.cwd().name+"__round-0/environment/CONTRACT.md").read_text()
def replace(a,b,v):
 global s
 s=s[:s.index(a)]+v+s[s.index(b,s.index(a)):]
replace("The two acquisitions","Treat each case", """The acquisitions, stationary references and geometry are registered to one scanner frame. The target corresponds to a reference heartbeat with known volume flux. The acquisitions combine slabs from different beats. There is no time series or history across calls. """)
s=s.replace("The runner imports","Return the same velocity from the two stages called directly and from estimate, including on repeated calls in different orders. Maximum absolute component difference must be ≤ 1e-12. The corrected array may be read-only. The runner imports")
s=s.replace("Budget for all 384 calls together including scoring","Budget for 384 scored cases, three additional direct stage checks, four repeat calls and scoring together").replace("Keep total memory under 3 GiB.","Peak process RSS must be ≤ 3 GiB.")
replace("| measure |","| static_pos", """| measure | N,2,3 | Principal phase expressed in velocity units per encoding and scanner component |
| magnitude | N,2,3 | Dimensionless modulus of the same complex sample |
| gain | N | Nominal moving signal fraction, dimensionless, before slab bias |
| sigma | N | Dimensionless noise standard deviation per real or imaginary part |
| venc, high | scalars | Positive half-periods V₀, V₁ in m/s for channels 0 and 1 respectively |
| slab | N | Zero-based acquisition slab index, section // 5 |
""")
replace("For clean velocity","## Physical checks", """The background B(p) is an unwrapped additive scanner velocity offset shared by both channels. Each component is an unknown polynomial of degree at most two in Cartesian position. Stationary tissue measures B directly, with independent centered Gaussian component noise of uniform standard deviation 0.004 to 0.014 m/s within a case. Up to 21% of static vectors may have gross additive errors. Static points have no index correspondence with lumen points.

Both acquisitions are phase encoded. For node i, channel a and scanner component c let V = (venc, high)[a], h = slab[i], v = clean reference velocity. A dimensionless unknown beat factor t[h,a] in [0.75,1.25] scales fluid velocity. Each slab and channel also has an unknown additive bias b[h,a] in [−0.18,0.18] in the moving signal fraction. Both are constant across a slab and all three components. They may jump independently between slabs and between channels. Neither affects the static observations or the reference flux. No calibration labels are supplied.

The normalized voxel signal is a coherent sum of stationary and moving contributions. With imaginary unit j, the observation model is

    f = clip(gain[i] + b[h,a], 0.18, 0.98)
    S = exp(j π B_c(pos[i])/V) * (1 − f + f exp(j π t[h,a] v[i,c]/V))
    Z = S exp(j φ[i,a,c]) + ε_real + j ε_imag
    measure[i,a,c]   = V Arg(Z)/π
    magnitude[i,a,c] = |Z|

Arg uses the principal branch [−π,π). Component noises ε_real and ε_imag are independent centered Gaussians with standard deviation sigma[i]. Inliers have φ = 0. Up to 15% of interior vectors per channel before masking can have arbitrary component phase errors. A corrupted vector can retain plausible magnitude. Each observed vector has all three components in both arrays. A missing vector has all three entries NaN in both arrays. Neither channel observes wall nodes. There are random missing vectors and contiguous gaps, including points with neither observation. Each scored case has at least one such interior point.

For scored cases venc lies in [0.30,0.46], high in [0.85,1.10], gain in [0.30,0.95] and sigma in [0.10,0.21]. The higher range channel is sparser on average. Measurements wrap in scanner axes. The provided corrected array subtracts B in velocity units without changing the stored magnitudes. It need not lie in the principal interval. The target and background are unwrapped. The smoke fixture exercises only shapes and finite outputs and need not follow the scored ranges.

""")
s=s.replace("following five","following six").replace("    Momentum    =", "    Momentum    =")
s=s.replace("For Secondary the division by U_i² is inside the mean. Each hidden regime uses its own arithmetic mean over 32 independent instances.", """    Blind       = sqrt(mean_{i in G} norm(e_i)² / U_i²)

G contains exactly the non-wall nodes missing both channels. For Secondary and Blind the division by U_i² is inside the mean. Each hidden regime uses its own arithmetic mean over 64 independent instances.""")
s=s.replace("²))\n\n    Blind","²))\n    Blind")
p.write_text(s.split('| Group |')[0]+'''| Group | Field | Secondary | Wall | Continuity | Momentum | Blind |
|---|---:|---:|---:|---:|---:|---:|
''')
