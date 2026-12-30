from pathlib import Path
import json,datetime
root=Path(__file__).resolve().parent
author=root.parents[1]
task=author.name
jobs=author.parents[1]/'synth/b-verify-jobs'
data={}
times={}
def load(p):
    return json.loads(p.read_text())
def collect(agent,d):
    r=load(d/'results.json')
    reward=float((d/'reward.txt').read_text())
    assert r['counts']['total']==25 and reward==float(agent in ['oracle','replay']) and not r['error']
    data[agent]=r
for agent in ['oracle','nop']:
    d=jobs/(task+'-'+agent)
    stats=load(d/'result.json')['stats']
    assert stats['n_completed_trials']==1 and stats['n_errored_trials']==0
    trial,=d.glob('*/result.json')
    r=load(trial)
    assert not r['exception_info']
    v=r['verifier']
    start,end=(datetime.datetime.fromisoformat(v[k].replace('Z','+00:00')) for k in ['started_at','finished_at'])
    times[agent]=(end-start).total_seconds()
    collect(agent,trial.parent/'verifier')
    assert r['verifier_result']['rewards']['reward']==float(agent=='oracle')
for agent in ['standalone-bypass','translation','strong','archived','prior','replay']:
    collect(agent,root/('replay-log' if agent=='replay' else agent))
assert data['replay']['cases']==data['oracle']['cases']
assert all(r['peak_bytes']<3*1024**3 for r in data.values())
limits=dict(zip(['landmark','surface','overlap','volume','cycle','bending'],zip([.501,1.314,.061,.361,.00318,.511],[.740,1.67,.1051,.596,.00441,.635])))
lines=[]
write=lines.append
def table(header,rows):
    def line(a): write('| '+' | '.join(map(str,a))+' |')
    line(header)
    line(['---']*len(header))
    for row in rows: line(row)
    write('')
write('''# Independent verification of bidirectional MRI registration

**Needs Role A repair.** The native oracle earned 1.0. Bending misses the separate 15% release margin. The published reward limits remain unchanged.

## Scope and independence

All eight public files matched the handoff digests. No personal authors, paper identifiers, repository links, internal host or user names, local paths or mirrors appeared. The required organizational MIT notice remains. The authorized ARM64 imaging base defaults to root. The public execution contract and zero accelerator reservation specify CPU. The stack name is the base image category. No invalid MRI inputs or GPU requirements were added.

This run preserved the prior suite under `b-controls/independent/previous`. The new five-file verifier was written from the public contract and frozen in `b-controls/independent/frozen.sha256` before opening the solution. After freezing, I checked the supplied scaling and squaring implementation against lines 909–926 of the local upstream TransMorph model. The worker imports the workspace classes, exercises the sampler with differentiable tensors, calls estimate with images and spacing, and passes the returned velocity through VecInt in both directions. The trusted process independently builds its own PyTorch grid and integrates the submitted velocity for comparison. It never accepts saved predictions. This checks functional execution of the interfaces. It cannot certify source identity against deliberately hostile Python or native code.

## Workloads and scoring

Six equally represented regimes cover anisotropic sampling, inverted contrast, receive bias, blur with extra noise, a focal intensity change and a shifted ghost. Each contributes two of twelve equally weighted MRI pairs. Ellipsoidal folded tissue with bilateral labels, ventricles, deep regions and correlated texture is sampled in a shared material frame. A seeded sum of smooth modes plus translation generates the stationary deformation. SciPy integrates both signs. These phantoms test engineering behavior and provide no clinical validation.

All 25 checks are mandatory. Six pull and derivative probes and six integration probes cover two precisions, boundary extension, batches, vector channels and 0, 3 and 7 compositions. Twelve pair checks and a pooled check score all six errors. Each pair checks the central determinant, eight signed axial stencils and two diagonal stencils throughout both interiors. Each direction uses 32 landmarks per label, a reflected surface mask, nearest label transport with closed bounds, central log volume, reference-corrected round trips and physical second differences. The first prediction is repeated. The private audit in `audit_new.py` checked ties, bounds, collapsed and reflected maps. In all 24 directions the true pull lowered squared image error relative to identity and the reversed pull raised it. Reference self-errors were below 1e-12.

Harbor copies the tests into the main container. A fresh isolated Python worker runs as UID 65534 in a temporary directory for each suite. Only input tensors and metadata cross into the worker. Cases share that worker. The parent checks finite fixed-size results, monitors cgroup memory every 50 ms and records failures. The shell initializes failure output before the 570 s watchdog and removes the temporary directory on exit.

## Native Harbor 0.28.0
''')
table(['Agent','Reward','Seconds','Sampled peak bytes','Exceptions'],[[k,float(k=='oracle'),times[k],data[k]['peak_bytes'],0] for k in times])
write(f"The 600 s budget gives {600/times['oracle']:.3f}× the oracle time. The minimum oracle determinant was {min(c['minimum'] for c in data['oracle']['cases'] if 'minimum' in c)}. An offline replay capped at 3 GiB including swap reproduced every oracle case record exactly. Its cgroup peak was {(root/'replay.txt').read_text().splitlines()[-1]} bytes.\n")
write('## Discrimination\n')
def pairs(k): return data[k]['cases'][12:24]
def bad(k): return [c['id'] for c in pairs(k) if not c['passed']]
table(['Run','Pass','Fail','Failed pair IDs','Reward'],[[k,r['counts']['pass'],r['counts']['fail'],str(bad(k)),float(r['counts']['fail']==0)] for k,r in data.items()])
write('''The standalone script computes a centroid prediction outside the imported path. Translation repairs the sampler and estimates a constant mask shift. Strong uses local intensity normalization and a mask channel, centroid initialization, symmetric midpoint warps, robust image gradient forces, three scales and physical Gaussian regularization over 60 updates. Archived replays the saved earlier strategy. Prior uses the pre-repair optimizer from evidence/r2/original.py. No control files are in the task. A separate malformed-output probe changed the starter velocity from three channels to two. The worker stopped at the shape check, and the grader recorded 2 passes, 11 failures and reward 0.0.

## Numerical comparison

Headroom equals 100 × (1 − measured / ceiling). Case rows show the maximum for each solver separately. IDs are zero-based.\n''')
def metric(k,key,i):
    return data[k]['cases'][12+i]['metrics'][key]
def worst(k,key):
    return max((metric(k,key,i),i) for i in range(12))
rows=[]
defects=[]
details=[]
for key,(pool,case) in limits.items():
    for name,lim in [('pool',pool),('case',case)]:
        def val(k):
            return (metric(k,key,12),'pool') if name=='pool' else worst(k,key)
        x,i=val('oracle')
        y,j=val('strong')
        rows.append([key,name,x,i,y,j,lim,f'{100*(1-x/lim):.6f}%'])
    for i in range(13):
        x=metric('oracle',key,i)
        lim=pool if i==12 else case
        if x>lim*.85:
            margin=100*(1-x/lim)
            label='pool' if i==12 else f'case {i}'
            defects.append(f'ORACLE_HEADROOM: {key} {label} = {x} against {lim}, {margin:.6f}% margin. Required <= {lim*.85:.8g}.')
            details.append([key,label,data['oracle']['cases'][12+i]['family'],83571+137*i if i!=12 else '-',x,metric('strong',key,i),lim,f'{lim*.85:.8g}'])
table(['Metric','Scope','Oracle','ID','Strong','ID','Ceiling','Margin'],rows)
write('## All release margin misses\n')
table(['Metric','Scope','Regime','Seed','Oracle','Strong','Ceiling','15% guard'],details)
write('''## Reproduction and repair

From the repository root, verify the frozen hashes, then run the following commands. The replay regenerates every counterexample. Filter the results by the case IDs above. Landmark seeds are 745 + twice the case ID plus the direction index. Full native results are under `synth/b-verify-jobs` in the task’s oracle and nop job directories. Manual results are in each named control directory under `b-controls/independent`.

```bash
id=bme-125-medicalimage-beyond-the-lumir-chal
b=authoring/$id/b-controls/independent
sha256sum -c "$b/frozen.sha256"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/replay"
for control in standalone-bypass translation strong archived prior; do
    bash "$b/run" "$control"
done
docker rmi -f bmebench-b-$id:verify
```

Recheck the tradeoff between smoothing and recovery of physical curvature on the identified pairs. Keep the seeds fixed and verify both the pooled and worst-case bending guards alongside the other five metrics. The archived tests remain available for regression testing.''')
assert defects and times['oracle']<=150
(author/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(status='needs_a_repair',defects=defects),indent=2))
