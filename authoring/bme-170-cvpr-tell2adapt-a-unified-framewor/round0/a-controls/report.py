from pathlib import Path
from limits import POOL,MAXIMUM

root=Path(__file__).resolve().parent
logs=root/'logs/locked'
def read(name):
    return (logs/name).read_text().splitlines()
def field(lines,key):
    return next(x for x in lines if x.startswith(key+' ')).split()[1:]
def numbers(lines,key):
    return list(map(float,field(lines,key)))
def display(xs):
    return ' | '.join(f'{x:.7f}' for x in xs)
print("""# Role A engineering report

## Scope and fit

The task extends the independent statistical refinement engine from §3.3 of the source identified in PROVENANCE.md. The source ships the numerical implementation, class-specific distributions and tests. This stage accepts segmented images and probability maps directly. The task uses that boundary so no foundation-model inference, prompt API, trained weights or stochastic distillation is involved. The base remains the authorized ARM64 imaging image. CPU execution fits the budget, so gpus = 0 and no compose overlay is shipped.

A cycle is a 2D short-axis image sequence with two competing ventricular appearances. Phantom motion, eccentricity, regional strain, variable thickness and partial-volume boundaries evolve through 14 phases. A 360-ray continuous model defines the interfaces before sampling. We simulate spatially varying receive gain, contrast loss, local papillary structures, blur, structured ghosts, diffuse texture and complex Gaussian noise before magnitude formation. Corrupted coarse boundaries and per-class confidence maps include temporally correlated failures and saturation. These are synthetic model outputs. The second appearance is a matched moving distractor, a controlled stress test of false localization. The thresholds have no asserted clinical validity.

## Critical path and controls on integration

The original loader reads the priors once per cine. Each 80 × 152 frame goes through alias resolution, connected components, category-specific density evaluation and raw-score threshold code. The immutable driver exposes those scores, decisions, areas and locations for association. With few components the common cutoff alone often retains everything. Selecting an index fixes each origin for both boundaries. A wrong track immediately fails. The trusted runner checks the original class prefix and the entire driver and prior asset before import. Both required implementations live in the original class. A separate solution cannot replace its entry point.

The read-only source comparison in a-controls/compare.py matched all 168 masks, complete reports and 672 component scores on one development cine per regime. Picking the highest joint density independently mislocalized 29 of these frames. The reference made zero such errors. The solver optimizes closed-cycle component assignment, samples the signed interfaces, then fits coupled subpixel surfaces using multiscale evidence, a moving coordinate frame, robust thickness initialization, shading and partial-volume residuals. Temporal and angular regularization act differently on translation, common deformation and wall thickness. There is no access to hidden geometry or simulator constants at run time.

The public contract pins scan order, component ties, centroid coordinates, periodicity, raster boundaries, padding, surface neighborhoods, area rates, sectors, units and all thresholds. The private scorer evaluates a 69-pixel square around the nearest integer centroid, sufficient under the radial bound with a background margin. Target rays are intersected by 22 bisections of [0,35] pixels. The resulting sub-0.00001 pixel uncertainty is negligible. The metric audit includes exact-target zeros, wrong tracks, crossed and oversized contours, a known one-pixel wall expansion and a two-increment cyclic area check. All 12 regimes passed. A second implementation in crosscheck.py used full-frame rendering and bidirectional k-d tree distances. It agreed on all five metrics within 1e-11 on another cine per regime.

## Calibration and independent verification

The initial gradient-only solution lost to a strong control on thickness. Robust tissue fitting and coupled motion estimation corrected this. Development seed 1703 and calibration probe 9831047 exposed instability in maxima with small regime sizes. We expanded to 36 cines per regime. A further validation probe (456924) passed but had only 14.38% margin on the worst thickness error under 0.643 mm. We set this cap to 0.650 mm. A second probe (932107) had a 24.63% margin on the same worst-case gate. To reduce sampling variance we doubled only the slow-flow cohort to 72 independent cines and retained equal weighting of all regime means. No further solver or threshold changes. We ran the frozen system on development and a fresh independent seed (726330). Each suite contains 468 independent cines, or 6,552 frames. NumPy SeedSequence receives the suite seed, regime index and within-regime index. Only the private evaluator generates targets. The command argument 36 is the base regime sample count.

Headroom is 100 × (limit − observed) / limit. Each worst value is the largest of 12 unrounded regime means on that axis. Five pooled gates and five worst-regime gates must all pass.

| Gate | Limit | Dev | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|""")
runs={}
for seed in [1703,726330]:
    a,b=[read(f'oracle-{seed}-{i}') for i in (1,2)]
    assert a[:15]==b[:15] and field(a,'digest')[0]==field(b,'digest')[0]
    assert all(field(x,'reward')==['1.0'] for x in [a,b])
    runs[seed]=a,b
names=['LV loss','Wall loss','ASD mm','Area rate 1/s','Sector mm']
for key,caps in [('POOL',POOL),('MAX',MAXIMUM)]:
    for i,(name,cap) in enumerate(zip(names,caps)):
        values=[numbers(a,key)[i] for a,b in runs.values()]
        assert all(.15<=1-v/cap<=.24 for v in values)
        print(f'| {key} {name} | {cap} | '+' | '.join(f'{v:.8f} | {100*(1-v/cap):.2f}%' for v in values)+' |')
print("""
The two consecutive runs of each suite matched byte for byte on all returned centroid and float64 radii arrays. Geometry, identity, schema and completeness require zero violations. Each run had zero. Every run earned 1.0.

| Seed | Times in seconds | Memory peaks in MiB | SHA-256 of outputs |
|---|---:|---:|---|
""".rstrip())
times=[]
for seed,(a,b) in runs.items():
    dt=[float(field(x,'digest')[-1]) for x in [a,b]]
    times.extend(dt)
    assert max(dt)<=120 and max(int(a[-1]),int(b[-1]))<=3*2**30
    print(f"| {seed} | {dt[0]}, {dt[1]} | {int(a[-1])/2**20:.2f}, {int(b[-1])/2**20:.2f} | `{field(a,'digest')[0]}` |")
print(f"""
The 600 s timeout is {600/max(times):.2f}× the slowest measured suite. Timing covers synthesis, reconstruction and grading, excluding interpreter startup. Memory is the container's cgroup memory.peak. No CUDA device was requested.

## Negative controls

| Submission | Reward | LV | Wall | ASD | Area rate | Thickness | Failure |
|---|---:|---:|---:|---:|---:|---:|---|""")
for name in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    r=read(name)
    assert field(r,'reward')==['0.0']
    if name in ['nop','standalone_bypass']:
        print(f'| {name} | 0.0 | — | — | — | — | — | Unimplemented class entry point |')
    else:
        assert all(a>b for a,b in zip(numbers(r,'POOL'),POOL))
        print(f'| {name} | 0.0 | {display(numbers(r,"POOL"))} | All five pooled limits |')
print("""
The bypass ships a separate callable reconstruction function, tested on the public smoke input, leaving the starter untouched. The static control uses full cyclic association and smooths the two raw mask interfaces independently. The strongest control uses the same cyclic association as the reference, cubic polar resampling, signed normalized gradients, alternating angular dynamic programming with two laps and staggered seams, motion-corrected temporal and thickness costs, and subpixel refinement. It completed every cine with valid geometry. Its failures are quantitative.

| Regime | LV | Wall | ASD | Area rate | Thickness | Missed per-regime gates |
|---|---:|---:|---:|---:|---:|---|""")
bad=multi=0
for row in r[:12]:
    key,*rest=row.split()
    vals=list(map(float,rest))
    missed=[label for label,v,cap in zip(names,vals,MAXIMUM) if v>cap]
    bad+=bool(missed)
    multi+=len(missed)>=2
    print(f'| {key} | {display(vals)} | {", ".join(missed) or "None"} |')
assert multi>=4
print(f"""
The competent baseline missed at least one regime gate in {bad}/12 regimes and at least two gates in {multi}/12. The latter count is used for the conservative status field. The result measures this numerical baseline. No live frontier-agent trial was run.

## Reproduction and handoff

Build from the task's environment directory with `docker build -t bmebench-a-bme-170-cvpr-tell2adapt-a-unified-framewor:dev .`. In the private a-controls directory run `./run oracle 1703 36` and `./run oracle 726330 36` twice each. Substitute each control name above for oracle with seed 1703. The wrapper uses fresh network-disabled, auto-removed containers limited to two CPUs and 3 GiB. The solution and private controls are mounted read-only. The recorded runs are in a-controls/logs/locked. The source parity check additionally mounts the pinned checkout read-only at /source. Use PUBLIC-HANDOFF.md to check the public files. The private Role A evaluation harness remains outside the agent workspace and is separate from Role B's independent verifier.
""")
