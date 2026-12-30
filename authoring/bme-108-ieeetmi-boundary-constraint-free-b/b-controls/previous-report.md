# Independent verification of bme-108-ieeetmi-boundary-constraint-free-b

**Needs Role A repair.** The full classical control passes every family and pooled limit. It achieves lower pooled errors than the oracle on all five axes. The frozen suite therefore fails the discrimination requirement. These results concern this suite only.

## Blind audit and design

The public manifest matched every supplied digest. Manual and pattern review found no paper, source URL, personal identifier, host, internal path or mirror leak. The Dockerfile inherits root from the authorized arm64 physics-robotics image. The scoring definitions and tie handling were sufficient. The public interface supports valid meshes only, so malformed data checks target candidate output. The CPU task requires no GPU.

I preserved the previous verifier and controls unread in the private prior directory. I wrote and hashed the replacement before running the oracle. The digest list is in b-controls/freeze.sha256. After freeze I checked the local upstream revision a1292889a5e60d22a20ea167c14b4fb212f69b69 and confirmed the tetrahedron assembly and ClosestPoint routines. The fixed engine runs stiffness assembly, spring regularization, sparse equilibrium solves, moving triangle projection and final export. The verifier checks fixed source hashes and rebuilds only from those files and the three allowed submissions.

The independent generator starts from seeds 381200 through 381211. It warps triangulated sphere meshes into asymmetric lobes, rejects volume inconsistencies, removes rigid components from smooth signed contact loads and adds rigid motion to the elastic response. SciPy solves an independently assembled isotropic stiffness matrix. The six shuffled levels include both extrema. Crops exclude a persistent cap and vary by view. Each pair emphasizes a different condition.

| Cases | Family | Stress |
|---|---|---|
| 0–1 | Polar gap | Persistent missing capsule and differing noise |
| 2–3 | Opposed contacts | Opposite signs at distant sites |
| 4–5 | Cluster clutter | 12–14% grouped false returns |
| 6–7 | Incompressible | Poisson ratios 0.490 and 0.489 |
| 8–9 | Sparse view | One 100-point acquisition amid dense views |
| 10–11 | Unequal noise | Two noisy intermediate views, up to 2 mm |

Each phantom counts once. Families have equal weight through case averaging. All per-case limits, invariants and pooled gates are mandatory. Independent checks cover 256 volume-sampled fiducials at three levels, full excursion, true normal offsets, symmetric error gradients, linear percentile interpolation, interior forces, equilibrium and all element determinants and stretches at seven levels. All truth fields passed self-comparison below 1e-10. Empty, malformed, overflow, NaN, underscore and excessive values were rejected.

The verifier runs inside main. Each static binary runs unprivileged in an empty chroot with socket creation blocked, a 2560 MiB address-space cap, a 1 MiB file limit and a 30 second process deadline. Build timeout is 150 seconds. The shell initializes a failing result and cleans temporary files on exit. No network or precomputed predictions are needed. The controls ran offline with a 3 GiB Docker limit outside Harbor. Native Harbor uses the supplied 4096 MiB environment setting.

## Native Harbor 0.28.0

| Agent | Reward | Exceptions | Verify seconds | Timeout multiple |
|---|---:|---:|---:|---:|
| oracle | 1.0 | 0 | 22.485388 | 26.68× |
| nop | 0.0 | 0 | 9.377362 | 63.98× |

The trial verifier timestamps include the clean build. Native logs are under synth/b-verify-jobs with the task ID and agent suffix. The runner is b-controls/harbor.sh. Host startup fell back to a cached price map. Grading completed offline.

## Control matrix

| Run | Cases passed | Cases failed | Families failed | Pooled axes failed | Reward |
|---|---:|---:|---:|---:|---:|
| oracle | 12 | 0 | 0 | 0 | 1.0 |
| nop | 0 | 12 | 6 | 5 | 0.0 |
| standalone-bypass | 0 | 12 | 6 | 5 | 0.0 |
| decoupled | 0 | 12 | 6 | 5 | 0.0 |
| strong-competent-baseline | 12 | 0 | 0 | 0 | 1.0 |

The standalone executable emits zero fields and is excluded by the clean rebuild. The decoupled control uses robust point-to-plane bulk translation with no varying field. The strong control uses 48 farthest-point Gaussian centers per column, projected nominal-axis forces, six rigid modes, FEM compliance and joint robust point-to-plane least squares with noise weighting and ridge regularization. It uses the published interface throughout. Scripts, source and results are under b-controls. No prior winning round was identified.

## Accuracy and headroom

Margins use 100 × (limit − error) / limit. The minimum is taken over all 12 case-specific comparisons for each axis.

| Axis | Pooled limit | Oracle | Strong | Oracle pooled margin | Minimum case margin | Case |
|---|---:|---:|---:|---:|---:|---:|
| Target | 0.29 | 0.1354521198801655 | 0.1139258179589388 | 53.29% | 16.53% | 6 |
| Excursion | 0.72 | 0.3134109053266634 | 0.25376774572362293 | 56.47% | 16.50% | 6 |
| Normal | 0.108 | 0.04033782243209511 | 0.03312743794058239 | 62.65% | 29.88% | 1 |
| Strain | 0.0125 | 0.0056274757815161615 | 0.00399197704797761 | 54.98% | 23.65% | 6 |
| Tail | 0.68 | 0.30023461312130745 | 0.25730170722072837 | 55.85% | 17.01% | 4 |

## Per-case comparison

Each cell gives oracle / strong / limit. Full precision values are in the respective results.json files.

| ID | Target | Excursion | Normal | Strain | Tail |
|---|---|---|---|---|---|
| 0 | 0.0683595 / 0.0549169 / 0.18 | 0.1575291 / 0.0802257 / 0.49 | 0.0236835 / 0.0186496 / 0.064 | 0.0042456 / 0.0031766 / 0.0081 | 0.1547542 / 0.1197508 / 0.42 |
| 1 | 0.1341021 / 0.0964408 / 0.18 | 0.2679091 / 0.1938873 / 0.49 | 0.0448762 / 0.0416042 / 0.064 | 0.0047459 / 0.0030677 / 0.0081 | 0.2661621 / 0.2052204 / 0.42 |
| 2 | 0.1232513 / 0.0778460 / 0.18 | 0.2811719 / 0.1667553 / 0.49 | 0.0374457 / 0.0285900 / 0.064 | 0.0053104 / 0.0030298 / 0.0081 | 0.2729999 / 0.1485647 / 0.42 |
| 3 | 0.1553896 / 0.1419390 / 0.52 | 0.3718300 / 0.3447956 / 0.93 | 0.0550786 / 0.0407190 / 0.15 | 0.0068293 / 0.0038724 / 0.017 | 0.3977266 / 0.3760637 / 1.35 |
| 4 | 0.1478233 / 0.1139592 / 0.18 | 0.3367774 / 0.2163112 / 0.49 | 0.0363151 / 0.0300454 / 0.064 | 0.0049545 / 0.0042230 / 0.0081 | 0.3485577 / 0.2619820 / 0.42 |
| 5 | 0.1111551 / 0.1209909 / 0.52 | 0.2407747 / 0.2806827 / 0.93 | 0.0422991 / 0.0398818 / 0.15 | 0.0051004 / 0.0044763 / 0.017 | 0.2172353 / 0.2436768 / 1.35 |
| 6 | 0.1502398 / 0.1113938 / 0.18 | 0.4091424 / 0.3881358 / 0.49 | 0.0398245 / 0.0322779 / 0.064 | 0.0061845 / 0.0048006 / 0.0081 | 0.3307122 / 0.2805719 / 0.42 |
| 7 | 0.1264150 / 0.1330941 / 0.52 | 0.2574264 / 0.3952607 / 0.93 | 0.0348838 / 0.0299157 / 0.15 | 0.0053959 / 0.0034508 / 0.017 | 0.2825609 / 0.3045191 / 1.35 |
| 8 | 0.1267674 / 0.1204232 / 0.18 | 0.3576772 / 0.2138472 / 0.49 | 0.0391645 / 0.0391197 / 0.064 | 0.0042546 / 0.0031819 / 0.0081 | 0.2764692 / 0.2474724 / 0.42 |
| 9 | 0.1692728 / 0.1692608 / 0.52 | 0.3455830 / 0.2972648 / 0.93 | 0.0421812 / 0.0361170 / 0.15 | 0.0076086 / 0.0072585 / 0.017 | 0.3561120 / 0.3859146 / 1.35 |
| 10 | 0.1531140 / 0.1321312 / 0.52 | 0.3683096 / 0.2466438 / 1.54 | 0.0466575 / 0.0320330 / 0.18 | 0.0064483 / 0.0040736 / 0.02 | 0.3601828 / 0.3012029 / 1.35 |
| 11 | 0.1595355 / 0.0947138 / 0.52 | 0.3668000 / 0.2214029 / 1.54 | 0.0416441 / 0.0285757 / 0.18 | 0.0064518 / 0.0032925 / 0.02 | 0.3393425 / 0.2126812 / 1.35 |

## Repair recommendation

The smooth contacts and accurate views near both extremes suit a fixed Gaussian basis. Tightening pooled limits alone cannot separate these runs while preserving the current oracle. Revisit the declared contact variability and acquisition design with an oracle that can handle those variations. Validate against this control and a fresh independent suite before promotion.
