from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parents[1]
jobs=Path('synth/b-verify-jobs')
def load(path): return json.loads(path.read_text())
data={}
print("""# Independent arterial wall verification

**Decision — needs_a_repair.** Specimen 6 fails all six individual limits and drives all six means above their ceilings. Preserve the frozen workloads during repair. The solution and public task files were left unchanged.

## Blind review and verification

All 28 public SHA-256 entries matched. No identifying publication, repository, machine, account or mirror strings were found. The authorized physics-robotics ARM64 base retains root. The public sources implement actual radial finite elements, a nonlinear skeleton, porosity-dependent permeability and global pressure closure. The contract specified all six metrics and the acceptance rule. The pre-existing tests were moved aside unread. The new suite was hashed in b-controls/current/freeze.sha256 before opening the solution or the previous control implementations.

Each fresh build checks the immutable source digests. The two submissions enter a temporary build, with runtime sources read-only. The unprivileged identification worker exits before the separate production sweep. An independent central-difference Newton solve with backtracking generates calibration and both validation references. Calibration states return to acquisition order before sensor effects. A trusted library recomputes global equilibrium, endpoints, reference ordering, volume change, solid area, fluid bounds, pressure drops, midpoint fraction and quadrature stresses from the states. Fields use two points per coarse cell and four per matched fine pair. No saved workspace output enters scoring.

Cases 0–1 have thin walls, 2–3 thick walls, 4–5 stiff skeletons, 6–7 compliant skeletons, 8–9 low permeability and 10–11 high pre-stretch. Each pair spans both coupling modes. Mesh counts cover every allowed even size. Fixed seeds 813527–813538 vary acquisition order, shared chirp, gauge error, drift, four disturbances and five missing readings. Separate malformed-output tests exercise rejection without adding undocumented input cases. A build check, twelve specimens and one cohort check give 14 records. Each specimen has equal weight in each cohort mean. Any failed check vetoes reward.

## Native Harbor 0.28.0 on Docker

| Agent | Reward | Pass | Fail | Exceptions | Verifier seconds | Timeout multiple | Sampled peak non-file MiB |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for name in ['oracle','nop']:
    root=jobs/(a.name+'-'+name)
    trial=next(root.glob('*/result.json'))
    meta=load(trial)
    assert meta['exception_info'] is None and not load(root/'result.json')['stats']['evals'][next(iter(load(root/'result.json')['stats']['evals']))]['exception_stats']
    sec=(datetime.fromisoformat(meta['verifier']['finished_at'])-datetime.fromisoformat(meta['verifier']['started_at'])).total_seconds()
    folder=trial.parent/'verifier'
    r=data[name]=load(folder/'results.json')
    reward=(folder/'reward.txt').read_text().strip()
    print(f"| {name} | {reward} | {r['counts']['pass']} | {r['counts']['fail']} | 0 | {sec:.6f} | {600/sec:.2f}× | {r['peak_nonfile_bytes']/2**20:.2f} |")
print("""
Harbor timestamps include harness overhead. The 600 s timeout clears the 4× requirement. The internal allowance is 565 s, with a 2600 MiB per-process address limit and sampled cgroup non-file memory check at 3 GiB. Sampling can miss short peaks. This CPU task uses no VRAM.

## Controls

| Control | Pass | Fail | Specimens failed | Families failed out of six | Reward |
|---|---:|---:|---:|---:|---:|""")
for name in ['nop','bypass','static','archived','strong','invalid']:
    if name!='nop':
        directory=b/name/'verifier'
        data[name]=load(directory/'results.json')
        assert float((directory/'reward.txt').read_text())==0
    r=data[name]
    failed=[row for row in r['cases'][1:13] if not row['pass']]
    print(f"| {name} | {r['counts']['pass']} | {r['counts']['fail']} | {len(failed)} | {len(set(row['family'] for row in failed))} | 0.0 |")
print("""
The starter and standalone compliance/Darcy bypass fail the bridge. Static uses a coupled solve with fixed material coordinates and simple optical and flow estimates. Archived replays the prior winning reviewer files competent.py and independent.cpp byte for byte. Strong extends that bounded inverse fit with a quadratic phase scan, joint chirp refinement and two regularized Gauss–Newton mesh corrections using all six fields. Invalid returns fractional mode or NaNs.

## Normalized errors and headroom

Headroom is 100 × (1 − oracle / ceiling). The maximum is over twelve specimen scores. Comparisons use unrounded values.

| Axis | Statistic | Oracle | Strong | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|""")
axes=list(data['oracle']['cases'][1]['scores'])
def values(name,key):
    return [r['scores'][key] for r in data[name]['cases'][1:13]]
for key,mean,cap in zip(axes,[.45,.389,.392,1.01,1.26,1.23],[.627,.592,.598,1.24,1.28,1.51]):
    for label,bound in [('Mean',mean),('Maximum',cap)]:
        o,s=[max(values(n,key)) if label=='Maximum' else data[n]['cases'][-1]['scores'][key] for n in ['oracle','strong']]
        print(f'| {key} | {label} | {o!r} | {s!r} | {bound} | {100*(1-o/bound):.2f}% |')
print("""
## Reproducible counterexample

Zero-based specimen 6 uses seed 813533, n = 20, inner radius 0.293 mm and thickness 0.128 mm. The latent vector is [159, 9, 1.41, 4.2, 0.063, 0.44, 0.0033, 0]. The four lost rows are 2, 3, 6 and 9. The oracle selected mode 0 and excluded those exact rows. Its final cost was 0.48858144040077933. K landed at its lower bound of 6 kPa. Replaying the unmodified transfer with the latent vector isolated the error to calibration.

| Axis | Oracle 6 | Strong 6 | Latent transfer 6 | Individual ceiling |
|---|---:|---:|---:|---:|""")
for k,lat,cap in zip(axes,[.19393724,.18140703,.40404595,.70322983,.95764726,.46978373],[.627,.592,.598,1.24,1.28,1.51]):
    print(f"| {k} | {values('oracle',k)[6]} | {values('strong',k)[6]} | {lat} | {cap} |")
print("""
## Repair evidence

Increasing clean and joint evaluation budgets to 150 and 450 alone left the same local minimum. In a separate diagnostic with the selected mode held fixed, restarting the joint fit at (K, beta, gamma) = (10, 1.5, 4.5) reduced the cost to 3.094112718590628e-08. Starts at (14, 2, 5) and (18, 2.5, 6) also converged near that cost.

A private full-suite probe preserves mode selection, uses up to 450 evaluations for joint refinement and tries the first restart when the best cost still exceeds 1e-5. It retains the lower-cost fit. This diagnostic has no access to latent values or verifier files. It is separate from both the native oracle and the independent controls.
""")
probe=load(b/'probe/verifier/results.json')
print('The probe scored', (b/'probe/verifier/reward.txt').read_text().strip(),'with',probe['counts']['pass'],'of 14 checks passing.')
print("""
| Axis | Probe mean | Mean margin | Probe maximum | Maximum margin |
|---|---:|---:|---:|---:|""")
for k,mean,cap in zip(axes,[.45,.389,.392,1.01,1.26,1.23],[.627,.592,.598,1.24,1.28,1.51]):
    avg=probe['cases'][-1]['scores'][k]
    peak=max(r['scores'][k] for r in probe['cases'][1:13])
    print(f'| {k} | {avg:.10f} | {100*(1-avg/mean):.2f}% | {peak:.10f} | {100*(1-peak/cap):.2f}% |')
print("""
The restart alone still misses the required 15% mean porosity headroom. Its score of 0.3470752045 must fall to 0.3332 or lower at the current ceiling. Role A should address both calibration convergence and the porosity weight in mesh transfer, preserving pressure margin (mean score at most 0.8585), then rerun both native baselines.

## Replay from the repository root

The Harbor script replaces only the two named verification jobs. Raw native results live under synth/b-verify-jobs in the task's -oracle and -nop jobs. Private results, diagnostic logs, control sources and the freeze manifest live in b-controls/current.

```bash
id=bme-121-biomechanics-a-biphasic-modeling-f
b=authoring/$id/b-controls/current
sha256sum -c "$b/freeze.sha256"
docker build --network none -t "bmebench-b-$id:verify" "tasks/$id/environment"
for control in bypass static invalid archived strong probe; do
    bash "$b/run.sh" "$control"
done
for diagnostic in diagnose refine restart; do
    bash "$b/$diagnostic.sh"
done
docker rmi -f "bmebench-b-$id:verify" || true
bash "$b/harbor.sh"
```
""")
