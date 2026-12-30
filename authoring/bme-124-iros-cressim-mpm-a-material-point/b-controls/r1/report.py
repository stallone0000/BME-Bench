import json,datetime,math
from pathlib import Path
b=Path(__file__).resolve().parent
a=b.parents[1]
repo=a.parents[1]
def read(f): return json.loads(f.read_text())
def harbor(agent):
    job=repo/'synth/b-verify-jobs'/f'{a.name}-{agent}'
    trial=next(job.glob('*/result.json'))
    v=read(trial)['verifier']
    dt=lambda key:datetime.datetime.fromisoformat(v[key].replace('Z','+00:00'))
    data=read(trial.parent/'verifier/results.json')
    reward=(trial.parent/'verifier/reward.txt').read_text().strip()
    errors=read(job/'result.json')['stats']['n_errored_trials']
    sec=(dt('finished_at')-dt('started_at')).total_seconds()
    print(f"| {agent} | {trial.parent.name} | {reward} | {errors} | {sec:.6f} | {data['sec']:.6f} |")
    return data
print("""# Role B verification, Round 1

**Return to Role A.** The independent reaction-only estimator passed 115/115 twice. Both runs scored 1.0 and agreed on every numerical score. All six duration families and all six pooled metrics passed. This violates the strong-control requirement even though the archived Round 0 winner fails.

## Native Harbor 0.28.0 on arm64

| Agent | Trial | Reward file | Exceptions | Harbor verifier seconds | Grader seconds |
|---|---|---:|---:|---:|---:|""")
oracle=harbor('oracle')
nop=harbor('nop')
print("""
The 600 s timeout exceeds four times 28.054429 s (112.217716 s). Both jobs used the shared Docker environment. Raw trials are in the task's oracle and nop directories under `synth/b-verify-jobs`. The launcher issued a model-cost lookup warning outside the container. The verifier requires no network.

## Independent verifier

The public handoff hashes matched. The public text and source scan found no paper identifiers, attribution, host, user, internal path or mirror leaks. The CPU image inherits root from `bmebench-base-physics-robotics:arm64`. The supplied C++ engine uses quadratic 3-D MLS-MPM scatter/gather, particle memory, arc and strand projections and rigid reactions. No GPU path is required. I found no conflicting scoring or tie rules.

I retained the fixed acquisition inputs, schedules and specimen vectors to respect the twelve-record contract. I replaced the prior grading code and regenerated all 24 replay references before opening the solution. The independent solver in `b-controls/r1/model` eliminates each nodal velocity, solves the twelve rigid velocity components and tests the eight spring and release states using a two-dimensional compliance matrix. The largest absolute changes from the supplied midpoint and target arrays were 0 and 0.00002098 respectively. The frozen manifest is `b-controls/r1/frozen.sha256`. The inputs and rebuild audit are preserved privately.

The verifier checks fixed digests, regular edits and sizes, builds from fresh sources, substitutes a double-precision impulse observer and checks host replay step counts. Each static invocation runs unprivileged in a fresh process with only the executable in its root. Limits cover address space, files, time and both output streams. The parser rejects malformed lengths, nonfinite values, invalid schedules and parameter ranges. Invalid serialized inputs are outside the public driver contract. The host checks particle position and determinants. The observer reconstructs both tool twists, nodal velocity, drag, spring residuals, irreversible release and energy changes even during fits. A failed prerequisite counts as a failed dependent case.

One build, twelve midpoint comparisons, twelve fits, twelve scored replays, 72 individual scores and six pooled scores give 115 mandatory checks. Each duration has equal weight with 18 checks and two distinct specimens. The joint gate requires every check. Replay filtering carries state through schedule wraps. The deformation comparison removes the identity tensor before computing the reference norm.

| Replay length | Layer axis | h | dt | tau | Calibration lengths | Payout increments in target traces | Frames with exactly one taut limb |
|---:|---|---:|---:|---:|---|---:|---:|""")
for g,n in enumerate([36,44,53,62,71,80]):
    panel=[read(b/'panel'/f'{i}.json') for i in [g,g+6]]
    h,dt,tau=map(float,panel[0]['replay'].split()[3:6])
    paid=one=0
    for d in panel:
        last=0
        for i in range(2+84*n,2+87*n,3):
            x,y,z=d['truth'][i:i+3]
            paid+=z>last
            one+=(x>0)!=(y>0)
            last=z
    print(f"| {n} | {'XYZ'[g%3]} | {h:g} | {dt:g} | {tau:g} | {', '.join(str(len(d['phase'])) for d in panel)} | {paid} | {one} |")
print("""
The sweeps vary tissue orientation, relaxation, inertia, contact geometry and preload. The recordings include clock offsets, changing filter runs, complementary exposure faults under load, disjoint dropout, drift, sparse marker visibility and background lock. Longer replays wrap the learned schedules.

## Control matrix

All controls used the frozen verifier, two CPUs, no network and a 3 GiB Docker memory ceiling. Peak memory includes compilation. Family failures count the six replay durations separately from the pooled gate.

| Control | Pass | Fail | Failed durations | Pooled failures | Reward | Grader s | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for name in ['nop','standalone','static','winner','adapted','strong-first','strong']:
    log=b/name/'log' if name!='strong-first' else b/name
    r=read(log/'results.json')
    c=r['counts']
    f=r['families']
    peak=(b/(name+'.log') if name!='strong-first' else log/'run.log').read_text().splitlines()[-1]
    print(f"| {name} | {c['pass']} | {c['fail']} | {sum(v['fail']>0 for k,v in f.items() if k.startswith('replay'))} | {f['pooled']['fail']} | {(log/'reward.txt').read_text().strip()} | {r['sec']:.3f} | {peak} |")
strong=r
print("""
The starter violates nodal balance. The standalone constructor exits with unloaded output, failing trace accuracy and fit shape. Static uses the complete independent mechanics with midpoint parameters and constant schedules. Winner is the archived Round 0 submission checked against its three file hashes. Its first replay violates the spring law. Adapted runs that winner's estimator with the new independent physics and still fails all six durations.

The strong control uses both tools, infers clock delay from edge loss, searches bandwidth runs with a 64-path beam, profiles the lag from each available tool, and fits normalized parameters, affine drift and lag increments with twelve annealed block-Cauchy Gauss–Newton updates. It reads no marker measurements, fixture metadata or target values. The independent physics passes every midpoint. The strategy uses deterministic classical inference and the supplied simulator.

## Quantitative comparison

Each duration row takes the larger error of its two specimens independently for each method. The pooled row uses all twelve. Margin is 100 times one minus error divided by ceiling. Values below are round-trip decimal representations. Per-specimen values remain in the corresponding results files.

| Frames | Axis | Oracle | Strong | Ceiling | Oracle margin | Strong margin |
|---|---|---:|---:|---:|---:|---:|""")
def scores(d,family,axis):
    cases=[c for c in d['cases'] if c['family']==family and c['name'].split('/')[-1]==axis]
    return max(c['value'] for c in cases),cases[0]['limit']
ratios=[]
for n in ['pooled',36,44,53,62,71,80]:
    family=n if isinstance(n,str) else f'replay-{n}'
    for axis in 'tissue interface linear moment marker deformation'.split():
        o,lim=scores(oracle,family,axis)
        s,_=scores(strong,family,axis)
        ratios.append(s/o)
        print(f'| {n} | {axis} | {o} | {s} | {lim} | {100*(1-o/lim):.4f}% | {100*(1-s/lim):.4f}% |')
print(f"""
Minimum oracle margin is 18.2688% on pooled interface. All midpoint component discrepancies were zero. The largest strong/oracle ratio across these 42 gates was {max(ratios):.8f}. A ceiling retaining 15% oracle margin must be at least {1/.85:.8f} times the oracle error. No adjustment of these ceilings alone can reject this control while keeping that margin.
""")
lines=(b/'physics.log').read_text().splitlines()
rows=[list(map(float,l.split())) for l in lines[:-1]]
assert len(rows)==12 and all(len(r)==19 for r in rows)
def peak(j):return max(r[k+j] for r in rows for k in (0,5,12))
print(f"""A separate instrumented oracle run (`diagnose.sh`, `physics.log`) covered {int(sum(r[k] for r in rows for k in (0,5,12)))} contact calls. Peak nodal residual was {peak(1)} and peak spring residual was {peak(2)}. The maximum energy increase was {peak(3)}. Each limit is 0.0002. Maximum tension was {peak(4)} against 10000. Scored replay determinants including midpoints spanned {min(min(r[10],r[17]) for r in rows)} to {max(max(r[11],r[18]) for r in rows)} within [0.65, 1.45]. Peak container memory was {lines[-1]} bytes.

## Reproduction and repair

From the benchmark root run

```bash
id={a.name}
b=authoring/$id/b-controls/r1
(cd tasks/$id/tests && sha256sum -c ../../../$b/frozen.sha256)
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/run.sh" nop standalone static winner adapted strong
cat "$b/strong/log/reward.txt"
docker rmi -f bmebench-b-$id:verify || true
```

The strong source is `strong/identify.cpp` with SHA-256 `712e73427f8781f406a2ee712801843d8b36343d83447bf9284064841ec0684d`. The first and repeat runs agree exactly on all scores. The counterexample needs no oracle files.

Replaying the actual calibration vector and true schedules without correcting the unobserved preload gives pooled errors {(b/'floor.log').read_text().strip()} in table order. These nearly reproduce both methods. The preload offsets dominate the errors. The guaranteed clean tool at every exposure makes the marker stream dispensable here. For the next round, add observable calibration information about preload or score calibration-space accuracy separately. Consider intervals in which reliable marker motion is needed to disambiguate reaction faults. Change the public acquisition rules and oracle together, then validate on new draws against this same control. Retain headroom on each axis and require failures on at least two distinct regimes before promotion.""")
