from pathlib import Path
from datetime import datetime
import json
import sys
c=Path(__file__).resolve().parent
a=c.parent
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p):
    return json.loads(p.read_text())
times={}
data={}
rewards={}
for key in ['oracle','nop','standalone','static','malformed','prior','matched','competent']:
    path=c/key
    if key in ['oracle','nop']:
        path=next((jobs/(a.name+'-'+key)).glob('*/verifier'))
        r=read(path.parent/'result.json')
        assert r['exception_info'] is None and r['reward_valid']
        start,end=[datetime.fromisoformat(r['verifier'][k].replace('Z','+00:00')) for k in ['started_at','finished_at']]
        times[key]=(end-start).total_seconds()
    data[key]=read(path/'results.json')
    rewards[key]=float((path/'reward.txt').read_text())
    assert data[key]['counts']['total']==18
    if key in times:
        assert rewards[key]==r['verifier_result']['rewards']['reward']
    print(key,data[key]['counts'],rewards[key])
limits=dict(zip('geometry flux porosity pressure radial hoop'.split(),
                zip([.000769,.005,.0015,.00105,.00287,.0305],[.00183,.00926,.00471,.00216,.00501,.0712])))
lines=[]
put=lines.append
put('''# Blind arterial inflation verification

**Disposition — needs_a_repair.** The submitted oracle produced valid equilibrium states on all 96 loads. It missed six specimen checks and five mean ceilings. Every regime had a failure. No thresholds or fixtures were changed after freezing.

## Public audit and independence

All 28 public hashes matched the handoff. No identifying publication, repository, machine or mirror details were found. The approved ARM64 physics-robotics image starts as root. The manifest disables networking and requests CPU only. The moving mesh, profile interpolation, anisotropic skeleton, permeability and coupled residual are genuine upstream components. The public contract provides the scoring conventions used here. The old tests were moved unopened into the private preblind directory. The six replacement files were hashed in b-controls/blind.sha256 before opening the solution.

## Workloads and certification

Seeds 121370 through 121381 generate twelve equally weighted specimens. Each regime contributes one specimen per coupling mode and one sixth of each mean. IDs 0–1 lose registration at the four lowest loads, 2–3 at the four highest. IDs 4–5 and 6–7 test periods of 5 and 11 frames. IDs 8–9 use a 0.083 mm wall on a 0.395 mm lumen radius and 10–11 a 0.157 mm wall on a 0.253 mm radius. Meshes span 16 to 24 elements. Clock directions alternate, drift reaches ±0.0098, and three to five cells are missing. All fixtures retain flow readings. Removing every flow reading would make permeability unidentifiable because scaling permeability and signed flux together leaves the remaining channels unchanged.

A private damped Newton solve uses the hashed kernels to synthesize calibration states and held-out truth. Only the two submissions and checked public sources enter a fresh candidate build. Fitting and the bridge sweep run separately as an unprivileged user. Each exact sweep spans 0.8 to 22 kPa with the second load at 2. The trusted library reconstructs each state, reassembles the residual, and checks endpoints, orientation, volume, fluid fraction, signed flux, elemental drops, integrated midpoint pressure and solid area. Stress evaluation repeats the cached profile interpolation at both quadrature points. Geometry uses the three separately normalized ratios. One failed invariant or individual ceiling fails the specimen. Each axis also has a mandatory mean check. Missing specimens invalidate means.

The harness imposes a 565 second deadline and 2600 MiB per candidate process. It samples container RSS at roughly 40 ms intervals against 3 GiB. Sampling can miss short peaks or double count shared pages. Manual controls also use a 3 GiB Docker limit. The native run uses Harbor's shared main container and the manifest's 4096 MiB allocation.

## Harbor 0.28.0 and controls

| Run | Pass | Fail | Failed specimen IDs | Failed means | Reward | Verifier seconds | Sampled MiB |
|---|---:|---:|---|---|---:|---:|---:|''')
for key,d in data.items():
    bad=lambda cases:', '.join(z['name'] for z in cases if not z['pass']) or '—'
    rows=d['cases']
    put(f"| {key} | {d['counts']['pass']} | {d['counts']['fail']} | {bad(rows[:12])} | {bad(rows[12:])} | {rewards[key]} | {times.get(key,'—')} | {d['peak_sample_bytes']/2**20:.2f} |")
put(f"""
Both native trials had zero exceptions. The 600 second harness gives {600/times['oracle']:.2f}× the measured oracle verification time. The untouched starter fails the bridge. Standalone uses linear compliance and Darcy flow without assembly. Static uses a converging forward solve with constant material. Malformed returns eight NaNs. Prior replays the archived independent QR Newton solver and bounded joint fit with componentwise soft L1 refinement. Matched uses that estimator with the supplied forward solver. Competent builds on the independent fit by removing the four highest residual frames, refitting the remaining load coordinates, scanning 101 frequencies by harmonic regression and jointly refining frequency, amplitude, six phases, material, drift and true loads.

## Accuracy and headroom

Margin is 100 × (1 − oracle error / ceiling). A negative number indicates a violation. Maximum refers to the largest specimen error. All errors below are from complete sweeps.

| Axis | Statistic | Oracle | Competent | Prior | Matched | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|---:|---:|""")
margins=[]
for i,(axis,bounds) in enumerate(limits.items()):
    for j,limit in enumerate(bounds):
        def stat(key):
            rows=data[key]['cases']
            return max(z['errors'][axis] for z in rows[:12]) if j else rows[12+i]['value']
        values=[stat(key) for key in ('oracle','competent','prior','matched')]
        margin=100*(1-values[0]/limit)
        margins.append(margin)
        put('| '+ ' | '.join(map(str,[axis,['mean','maximum'][j],*values,limit,f'{margin:.3f}%']))+' |')
put('''
## Reproducible counterexample

Use specimen 1, seed 121371, descending acquisition, four low-load disturbances, reciprocal radial pre-stretch and a 7.2 frame clock. The following are the individual errors.

| Axis | Oracle | Competent | Ceiling |
|---|---:|---:|---:|''')
for axis,bounds in limits.items():
    put(f"| {axis} | {data['oracle']['cases'][1]['errors'][axis]} | {data['competent']['cases'][1]['errors'][axis]} | {bounds[1]} |")
put(f"""
{sum(m<15 for m in margins)} of twelve oracle statistics have less than 15% headroom. The oracle trims frames but models the remaining coherent pickup as independent uncertainty. Fit the common clock explicitly and verify recovery on fresh phase, frequency and acquisition draws. Include low and high band loss and wall extremes when calibrating the ceilings. Test against the clock-aware control before release. If a standard harmonic fit clears the limits, revise the measurement challenge and document it publicly. Avoid choosing seeds to rescue the oracle.

From the repository root, replay with the following commands. The native script replaces the two named Harbor job directories. The summary script reads the resulting trial files and private control outputs.

```bash
id={a.name}
c=authoring/$id/b-controls
sha256sum -c "$c/blind.sha256"
bash "$c/native.sh"
docker build -t bmebench-b-$id:verify tasks/$id/environment
for k in standalone static malformed prior matched competent; do bash "$c/run.sh" "$k"; done
docker rmi -f bmebench-b-$id:verify || true
python3 "$c/summary_blind.py"
```
""")
defects=['ORACLE_FAILED: native Harbor reward 0.0 with 7/18 checks passing. Specimens 1, 2, 5, 6, 8 and 10 fail. All means except pressure exceed their ceilings.',f'HEADROOM: {sum(m<15 for m in margins)}/12 continuous statistics below 15% margin. See B-REPORT.md for exact comparisons and seed 121371.']
if rewards['competent']==1:
    defects.append('STRONG_BASELINE_PASSED: independent trimmed harmonic least squares passed 18/18 including every regime.')
    put('**Additional release blocker.** The competent control passed all 18 checks with reward 1.0. The current task fails the required discrimination gate.')
elif sum(f['fail']>0 for k,f in data['competent']['families'].items() if k not in ['means','build'])<2:
    defects.append('Check competing-axis discrimination of competent fit in B-REPORT.md.')
(a/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
if '--status' in sys.argv:
    (a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',task_id=a.name,defects=defects),indent=2)+'\n')
