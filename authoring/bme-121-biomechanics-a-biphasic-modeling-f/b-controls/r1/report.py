from pathlib import Path
import json,datetime
base=Path(__file__).resolve().parent
a=base.parents[1]
task=a.name
repo=a.parents[1]
def read(p):
    return json.loads(p.read_text())
runs={}
print("""# Round 1 independent verification

**Needs Role A repair.** The submitted oracle fails five rapid fixation maxima on specimen 4. All eight histories satisfy every physical invariant. Even giving the oracle the exact latent material and bypassing identification leaves the same five failures. The mesh transfer method needs attention. This experiment does not establish global infeasibility.

## Blind design and execution

I checked the 28 public hashes, inspected the public tree for identifying metadata and found no provenance leaks. The image inherits root from the authorized physics-robotics ARM64 base. The arterial assembly, constitutive kernels, state vector and bridge form a real coupled solver. I found no contract ambiguity. I moved the pre-existing tests aside unread, wrote the new suite from the public files and froze it in b-controls/freeze.sha256 before accessing the solution.

The independent reference uses damped Newton with centered finite differences on the supplied global residual. The generator creates immutable ground truth offline. Each run copies only digest-checked sources and the two regular submissions to a new directory, rebuilds under the specified limits, and runs identify and the bridge separately as an unprivileged user. The bridge assembles residuals at three loads per hold. Independent quadrature checks nodal forces, pressure drops, endpoints, mid-wall fraction, porosity, Jacobian and solid area. The verifier updates binding from the submitted deformations and flux, checks both pore areas and every mass prefix, and compares the resulting histories to the independently generated fine mesh. No workspace predictions are used.

The 40 mandatory checks cover build, eight complete histories, 30 accuracy limits and resources. Every check is binding. The contract gives each specimen equal weight in each pooled mean and uses two-specimen maxima in each regime. Missing histories invalidate the dependent statistics. Aggregate memory is sampled, so transient spikes between samples can escape detection.

## Stress cases

Each pair covers both coupling modes, both assay delays, alternating clock directions, row reversals, five missing channels across different rows, four coherent registration errors and two corrupted detector pairs. All histories include repeated pressures, washout, a 22 kPa hold and both duration endpoints.

|Index|Regime|Elements|Mode|Lag|Period|Curvature|Filter|Inner rate|Outer rate|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
tests=repo/'tasks'/task/'tests'
import ast
design=ast.literal_eval(next(s.value for s in ast.parse((tests/'specimens.py').read_text()).body if isinstance(s,ast.Assign)))
fixtures=read(tests/'fixtures.json')
for i,(n,a0,h,m,T,B,alpha) in enumerate(design):
    print(f"|{i}|{fixtures[i][0]['regime']}|{n}|{m[7]}|{i%2}|{T}|{B}|{alpha}|{m[8]}|{m[9]}|")
print("""
## Native Harbor 0.28.0

|Agent|Trial|Reward|Exceptions|Verifier seconds|Timeout multiple|Sampled peak MiB|
|---|---|---:|---:|---:|---:|---:|""")
for name in ['oracle','nop']:
    job=repo/'synth/b-verify-jobs'/(task+'-'+name)
    trial=next(job.glob('*/result.json')).parent
    v=read(trial/'result.json')['verifier']
    end,begin=[datetime.datetime.fromisoformat(v[k].replace('Z','+00:00')) for k in ['finished_at','started_at']]
    sec=(end-begin).total_seconds()
    runs[name]=read(trial/'verifier/results.json')
    reward=(trial/'verifier/reward.txt').read_text().strip()
    errors=read(job/'result.json')['stats']['n_errored_trials']
    print(f"|{name}|{trial.name.split('__')[-1]}|{reward}|{errors}|{sec:.6f}|{600/sec:.2f}×|{runs[name]['peak_bytes']/2**20:.2f}|")
    (base/(name+'.json')).write_text(json.dumps(runs[name],indent=2))
print("""
## Discrimination

|Run|Pass|Fail|Valid histories|Accuracy passed / 30|Reward|
|---|---:|---:|---:|---:|---:|""")
for name in ['oracle','nop','bypass','static','strong','prior','malformed','latent']:
    if name not in runs:
        runs[name]=read(base/name/'results.json')
    r=runs[name]
    print(f"|{name}|{r['counts']['pass']}|{r['counts']['fail']}|{sum(x['pass'] for x in r['cases'][1:9])}|{sum(x['pass'] for x in r['cases'][9:39])}|0.0|")
print("""
The bypass supplies thin-wall dilation and an analytic flow approximation. Static uses a real nonlinear solve with fixed initial parameters. Malformed returns eleven zeros. Prior replays the recovered round 0 winner unchanged from a-controls/r0_winner. Strong extends the previous private independent mechanical control with both lag hypotheses, coupled two-region simulation, robust detector fitting followed by trimming, and bounded linearized six-axis mesh correction. It searches both coupling modes, fits pressure errors and drift, trims registration errors and fits the shared chirp. All its histories converge. Latent is a diagnostic using the oracle transfer routine with known physical inputs and is excluded from the wrong-control count.

## Accuracy and headroom

Headroom equals 100 × (1 − oracle / ceiling). The last column gives the minimum ceiling for 15% headroom at the observed oracle score. The table retains full score precision. All comparisons use unrounded values.

|Statistic|Axis|Oracle|Strong|Ceiling|Headroom %|Oracle / 0.85|
|---|---|---:|---:|---:|---:|---:|""")
for o,s in zip(runs['oracle']['cases'][9:39],runs['strong']['cases'][9:39]):
    v=o['value']
    l=o['limit']
    print(f"|{o['name']}|{o['family']}|{v}|{s['value']}|{l}|{100*(1-v/l):.3f}|{v/.85:.8f}|")
print("""
## Reproducible counterexample

Use zero-based index 4, seed 121104, n = 22, a0 = 0.35, thickness = 0.115 and latent vector [235, 14, 1.2, 6.7, 0.072, 0.38, 0.0028, 0, 0.019, 0.027, 1.61]. The exact observations and commands are in tests/fixtures.json at [4][0]. Each row below uses that specimen alone.

|Axis|Uncorrected error|Oracle|Exact-input transfer|Strong|Ceiling|
|---|---:|---:|---:|---:|---:|""")
for j,d in enumerate(fixtures[4][2]):
    o=runs['oracle']['cases'][27+j]
    vals=[runs[k]['cases'][5]['scores'][j] for k in ['oracle','latent','strong']]
    print('|'.join(map(str,['',o['family'],d,*vals,o['limit'],''])))
print("""
Role A should test transfer on both rapid fixation cases jointly. Even excluding specimen 4, specimen 5 has pressure 1.0522757891986763 against 1.19 and hoop 1.1770652258132388 against 1.38, both short of the 15% margin. Recheck the pooled scores after any change. The frozen workloads and public ceilings were kept intact.

From the repository root, the following regenerates the comparison and runs both native jobs. The native script replaces the two named job directories.

```bash
id=bme-121-biomechanics-a-biphasic-modeling-f
b="$PWD/authoring/$id/b-controls"
tag="bmebench-b-$id:verify"
(cd "tasks/$id/tests" && sha256sum -c "$b/freeze.sha256")
docker build -t "$tag" "tasks/$id/environment"
docker run --rm --network none -v "$PWD/tasks/$id/tests:/tests:ro" "$tag" sh /tests/generate.sh | sha256sum
bash "$b/r1/replay.sh" bypass static strong prior malformed latent
docker rmi -f "$tag" || true
bash "$b/native.sh" oracle nop
```

The expected fixture SHA-256 is 31e59592122fd7365d3b978c18b57c24a0194e9d844419a6c8b5998b4dab1dcb. The latent diagnostic snapshots this round's oracle. Refresh that diagnostic if changing the transfer algorithm.""")
