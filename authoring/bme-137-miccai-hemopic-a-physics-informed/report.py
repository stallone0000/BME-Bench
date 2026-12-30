from check import a,t,limits,margins,rows,result
from datetime import datetime
from pathlib import Path
import json,re
axes='Passage Transit Storage Arrival Response Flow'.split()
lines=[]
put=lines.append
def table(headers):
    put('')
    row(*headers)
    row(*['---']*len(headers))
def row(*values):
    put('| '+' | '.join(map(str,values))+' |')
def log(key):
    return (a/(key+'.log')).read_text()
def stats(key,reward):
    text=log(key)
    assert f'reward {reward}' in text
    m,s=re.search(r'real\s+(\d+)m([\d.]+)s',text).groups()
    peak=int(re.search(r'peak (\d+)',text)[1])/2**20
    assert peak<3072
    return round(int(m)*60+float(s),3),peak
put("""# Role A repair verification

## Physics and integration

The two editable upstream modules recover a strip input from 40 vessel candidates and fit coupled regional parameters from paired pressure resets. The fixed reporting pipeline calls the batched upstream relaxation and tracer engines for every submission. It also simulates a held-out reset and derives CBF, CBV and MTT. The independent grader checks the source hashes and function calls, immutable inputs, bounds, replay and central-volume identity. The CPU implementation uses the authorized ARM64 image with no network, GPU, clinical files or downloaded weights.

Each suite contains 12 acquisition protocols with five batches of 36 strips, 32 regions and 60 frames each. That gives 69,120 regional estimates. The independent Role B phantoms retain collateral delays, recirculation, low-flow territories, spatially varying detector mixing, coherent spikes, dropouts and pressure challenges. See B-REPORT.md for the exact protocol table. The generator, batch weights and metric definitions are unchanged. Four isolated workers under the same two-CPU quota can process batches across regime boundaries, with reductions still in index order.

## Repair and numerical checks

The original regime 1 witness produced V = 13.853453318610004. The repaired conversion projects the prior-weighted flow onto the interval compatible with both physical bounds at fixed fitted V/F. The witness now gives 13.0. All seven reported columns are bounded. Regime 6 starts at zero discharge. The tracer transition and drive share a 0.02 floor, with zero log-relaxation derivative on the clamped branch. CBF still uses unfloored outflow. See before.log and validation.log.

The reference fits two peak-normalized pulses using batched analytic derivatives, then jointly estimates transport, vascular fraction and drift using robust spatially coupled banded normal equations. Twelve refinement steps include low-frequency spatial regularization of vascular fraction. The single-region upstream routines import their optional SciPy functions on demand. The calibration pilot used the same regional fit with individual SciPy pulse fits. The final reference vectorizes these fits to reduce verification time.

The private validation script compared 480 trajectories against both original scalar routines, checked derivative columns, projected bounds and tested an early pulse with prolonged clamping. The latter numerical test deliberately uses a shorter time step outside the scored family to exercise nonzero sensitivity after the first sample.

```
"""+log('validation').strip()+"""
```

## Docker measurements

Run final-checks.sh to build, test, audit and remove the dev image. Each run has two CPUs and a 3 GiB cgroup limit. Peak is cgroup memory. The comparison uses all 139 recorded cases, including full precision batch scores. No wall time metric enters the numerical grade.
""")
table(['Suite','Reward','Checks passed','Seconds','600 s / time','Peak MiB'])
for suite in ['dev','blind']:
    assert result(suite+'-1')==result(suite+'-2')
    for i in [1,2]:
        key=f'{suite}-{i}'
        sec,peak=stats(key,1.0)
        assert result(key)==result(suite+'-1')
        assert result(key)['counts']==dict(total=139,fail=0,**{'pass':139})
        row(key,1.0,'139/139',sec,round(600/sec,2),round(peak,2))
job=Path((a/'repair-job.txt').read_text().strip())
native=next(job.glob('*/result.json'),None)
if native:
    trial=json.loads(native.read_text())
    timing=trial['verifier']
    elapsed=(datetime.fromisoformat(timing['finished_at'])-datetime.fromisoformat(timing['started_at'])).total_seconds()
    assert trial['exception_info'] is None
    assert (native.parent/'verifier/reward.txt').read_text().strip()=='1.0'
    assert json.loads((native.parent/'verifier/results.json').read_text())==result('dev-1')
    put(f"\nNative Harbor 0.28.0 returned 1.0 with no exception. All 139 cases matched dev-1. Verification took {elapsed:.3f} seconds ({600/elapsed:.2f}× timeout headroom). See repair-job.txt for the trial directory.")
put("""
In an initial two-worker test under heavy contention, verification took 120.304–132.981 seconds. That configuration scored 1.0 in native Harbor in 129.381 verifier seconds. Its logs are retained in two-worker/. The final four-worker configuration retains fresh processes, the 3 GiB aggregate memory guard, the two-CPU quota and the same scoring and seeds. The public contract and handoff reflect this scheduling change.

## Continuous gates

The previous limits were set on a different generator and left over 66% pooled headroom on five axes in B's diagnostic probe. recalibrate.py centers the two pilot suites (73149 and 984631) at 20.5% margin, rounding ceilings to six decimals. The independent holdout uses 42759316. Only the seed component changes. Each cell gives error and 100 × (limit − error) / limit. Decisions use unrounded errors.
""")
table(['Group','Run']+axes)
for i in [12,*range(12)]:
    group=i+1 if i<12 else 'Pool'
    row(group,'Limit',*[f'{v:.6f}' for v in limits[(i+1)%13]])
    for suite in ['dev-1','blind-1']:
        row(group,suite,*[f'{v:.8f} ({h:.2f}%)' for v,h in zip(rows(suite)[i],margins(suite)[i])])
put("""
## Negative controls

The untouched starter and standalone program leave the two upstream hooks unchanged. The static solver uses vessel medians, bounded priors and constant relaxation. The strong control is a byte-for-byte copy of Role B's independent solver. It rejects vessel outliers, fits pulse pairs, interpolates gaps, iteratively inverts spatial mixing, and jointly fits both runs with robust finite-difference Gauss–Newton, drift and priors.
""")
table(['Control','Reward','Pass','Fail','Failed regimes','Seconds','Peak MiB'])
for key in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    sec,peak=stats(key,0.0)
    r=result(key)
    failures=[c for c in r['cases'] if not c['pass']]
    groups={c['family'] for c in failures if c['family'].startswith('regime')}
    row(key,0.0,r['counts']['pass'],len(failures),len(groups) if groups else 'Source gate',sec,round(peak,2))
    if groups: assert len(r['cases'])==139 and all('error' in c for c in failures)
table(['Strong control']+axes+['Missed axes'])
multiple=0
for i,values in enumerate(rows(key)):
    missed=[ax for ax,v,cap in zip(axes,values,limits[(i+1)%13]) if v>cap]
    multiple+=i<12 and len(missed)>=2
    row(i+1 if i<12 else 'Pool',*[f'{v:.8f}' for v in values],', '.join(missed))
put(f'\nThe strong control exceeds at least two limits in {multiple} regimes.')
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
assert multiple>=4
for suite in ['dev-1','blind-1']:
    h=[x for group in margins(suite) for x in group]
    print(suite,min(h),max(h))
    assert min(h)>=15 and max(h)<=24
    assert all(stats(suite[:-1]+str(i),1.0)[0]<=120 for i in [1,2])
seed=json.loads((a/'seed_spec.json').read_text())
status={k:seed[k] for k in ['task_id','subdomain','stack','repo_url']}
status.update(status='ready_for_b',gpu_required=False,commit_sha=seed['head_sha'],
    real_system_mechanisms=['regional discharge relaxation','mixed-compartment tracer conservation',
    'paired pressure inversion with spatial mixing','central-volume mapping and pressure-response prediction'],
    wrong_controls_failed=4,strong_baseline_failed_regimes=len(groups))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
