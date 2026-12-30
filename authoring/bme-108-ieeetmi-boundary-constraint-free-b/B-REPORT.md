# Role B independent verification

**Needs Role A repair.** The new vector control beats the reference on all five pooled errors. It passes every per-case limit, the pool and all physical checks. The previous winning strategy now fails. The suite stayed frozen after this result.

## Design and integrity

The public manifest matched all 15 files. Review found no identifying or provenance leaks, and the authorized ARM64 physics image retains root. The supplied FEM3DD assembly, moving triangle projection and registration loop execute in a static C++ engine. The contract specifies inclusive ceilings, interpolation, weighting and valid input bounds. No scoring ambiguity was found.

The previous tests were moved aside unread. The new verifier was frozen before solution inspection. Digests are in b-controls/frozen.sha256. The verifier checks the fixed engine and Makefile against hashes, copies only sources into an empty build directory, and runs a serial build as an unprivileged user. Each fresh process runs inside a chroot with a socket filter, a 2560 MiB address-space cap, a 30 s timeout and a 1 MiB output cap. The build gets 150 s. Controls ran offline with a 3 GiB container cap. The public TOML specifies 4096 MiB and omits an explicit network policy. No public files were changed.

Two equally weighted phantoms per family use seeded asymmetric tetrahedral meshes, independent balanced oblique contacts, rigid offsets, six shuffled load levels, a persistent blind patch, incomplete crops and clustered plus scattered returns. The oblique family has 4 mm bulk shifts, occlusion retains about 44% per view before masking, stiff uses Poisson ratio 0.49, cluster has 18% contamination, focal uses nominal 32 mm contacts and heteroscedastic includes a 1.75 mm noise frame. Elastic RMS ranges from 0.51 to 0.57 mm per column. This independent distribution leaves substantial slack. These findings apply to this suite.

SciPy assembles the isotropic stiffness independently. The grader tests both equilibrium columns, interior forces, finite magnitudes, determinant and principal stretches at seven levels. It evaluates 256 embedded targets across three levels, excursion, area-weighted normal error, symmetric strain and the interpolated tail. All truth fields scored zero with valid physics. Empty, extra, nonfinite and over-limit outputs were rejected on all 12 fixtures. Injected interior force and excessive expansion triggered the expected checks. No malformed scan inputs were graded.

## Native Harbor 0.28.0

Both Docker jobs completed with zero exceptions. Trial verifier durations include compilation.

- oracle scored 1.0 in 27.178250 s.
- nop scored 0.0 in 11.275435 s.
The 600 s budget is 22.08 times the oracle duration.

## Discrimination

The 13 reported checks comprise 12 physical cases and one mandatory pool. Family counts exclude the pool.

|Run|Case pass/fail|Families passed|Pool misses|Reward|
|---|---|---|---|---|
|oracle|12/0|6/6|none|1.0|
|nop|0/12|0/6|Target, Excursion, Normal, Strain, Tail|0.0|
|standalone-bypass|0/12|0/6|Target, Excursion, Normal, Strain, Tail|0.0|
|decoupled|0/12|0/6|Target, Excursion, Normal, Strain, Tail|0.0|
|strong-competent-baseline|6/6|1/6|Target, Excursion, Tail|0.0|
|vector|12/0|6/6|none|1.0|

The standalone binary emits zero fields and is ignored by the rebuild. The decoupled control estimates one robust translation. The archived strong-competent-baseline uses 48 axial radial basis functions per column. The new vector control uses 36 farthest-point centers, each with three Gaussian force directions, transverse scale 0.32, rigid modes, net force and torque removal, equilibrium solves and robust joint point-to-plane updates. Its success triggers the repair rule.

From the repository root run bash authoring/bme-108-ieeetmi-boundary-constraint-free-b/b-controls/current.sh with the desired non-Harbor run name. Raw control records are in b-controls/current. Native records are in synth/b-verify-jobs under the task ID with -oracle and -nop suffixes.

## Accuracy and headroom

Headroom is 100 × (limit − oracle) / limit. Case rows use each solver’s worst value independently.

|Scope|Metric|Oracle|Vector|Limit|Oracle headroom|
|---|---|---:|---:|---:|---:|
|Pool|Target|0.105594785|0.102091450|0.225|53.07%|
|Pool|Excursion|0.232690777|0.229546513|0.48|51.52%|
|Pool|Normal|0.025078137|0.023142770|0.053|52.68%|
|Pool|Strain|0.004065269|0.003561951|0.0084|51.60%|
|Pool|Tail|0.231462084|0.218181465|0.5|53.71%|
|Case|Target|0.129426347|0.118831305|0.29|55.37%|
|Case|Excursion|0.328838299|0.325613484|0.58|43.30%|
|Case|Normal|0.032853331|0.031654501|0.083|60.42%|
|Case|Strain|0.004805627|0.004413277|0.012|59.95%|
|Case|Tail|0.297548298|0.279002006|0.65|54.22%|

Competent vector Gaussian solver scored 1.0 on 12/12 phantoms and the pool. In Target, Excursion, Normal, Strain, Tail order, oracle [0.1055947850871844, 0.2326907768302676, 0.02507813673789872, 0.004065269398738048, 0.23146208367533275], vector baseline [0.10209145033254469, 0.22954651252008806, 0.023142770174698377, 0.0035619514066832603, 0.21818146457379972], pooled limits [0.225, 0.48, 0.053, 0.0084, 0.5]. The archived axial winner failed 6/12 phantoms and the pool.
