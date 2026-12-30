from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parent
task=a.name
jobs=Path('synth/b-verify-jobs')
runs={}
times={}
for agent in ('oracle','nop'):
    j=jobs/(task+'-'+agent)
    meta=json.loads((j/'result.json').read_text())
    assert meta['stats']['n_errored_trials']==0 and meta['stats']['n_completed_trials']==1
    trial,=j.glob('*/result.json')
    m=json.loads(trial.read_text())
    assert not m['exception_info']
    v=m['verifier']
    times[agent]=(datetime.fromisoformat(v['finished_at'])-datetime.fromisoformat(v['started_at'])).total_seconds()
    runs[agent]=trial.parent/'verifier'
for name in ['bypass','translation','strong','archived','regularized']:
    runs[name]=b/(name+'-log')
data={k:json.loads((p/'results.json').read_text()) for k,p in runs.items()}
rewards={k:float((p/'reward.txt').read_text()) for k,p in runs.items()}
print(times,rewards)
for k,r in data.items():
    print(k,r['counts'],[(c['name'],c.get('failed_axes',c.get('error'))) for c in r['cases'] if not c['passed']])
def errors(k,i):
    return data[k]['cases'][i+1]['errors']
for key,lim,cap in zip(errors('oracle',0),[1.4,2.61,.125,.5,.0225,.86],[1.74,3.24,.15,.596,.0277,.93]):
    print(key,[(k,errors(k,12)[key],max((errors(k,i)[key],i) for i in range(12))) for k in ['oracle','strong','archived']])
lines=[]
add=lines.append
defects=['ORACLE_FAILURE: Case 11 (phase ghost, seed 70644) volume error 0.6290823016558715 exceeds 0.596. Native Harbor oracle scored 0.0.','ORACLE_HEADROOM: Case 6 bending 0.8334626385455327 exceeds the 15% guard of 0.7905 against 0.930.']
add('# Independent MRI registration verification\n')
add('**Needs Role A repair.** The release check requires 15% margin on every continuous limit. The oracle reward uses the published limits themselves.\n')
add('## Blind review and execution\n')
add('All eight public SHA-256 digests matched. I found no paper identifiers, personal authors, upstream links, local usernames, hostnames, internal paths or mirrors. The MIT organization notice is intact. The authorized ARM64 imaging base defaults to root. The public contract and zero GPU reservation require CPU execution. No undocumented invalid-image behavior was graded.\n')
add('I preserved the existing tests unread in `pre-B-tests/` and completed an independent verifier before opening the solution. After the first freeze, a diagnostic run exposed reversed half-flow signs in scan generation. I corrected the scan order, replaced the operator reference with explicit corner weights and restricted log access. The seeds and limits stayed fixed. All reported runs use the corrected freeze in `b-controls/frozen.sha256`. The post-freeze upstream check matched the supplied integrator to `TransMorph/models/TransMorph.py` at line 909.\n')
add('## Hidden workloads\n')
add('Two contrast settings each cover residual pose, anisotropic sampling, receive bias, elevated noise, focal signal change and phase ghosts. The pool gives each family one sixth of the weight. Every pair, operator check, resource check and pool gate is mandatory. The private check in `b-controls/check.py` confirmed all 12 true pulls reduce mean squared image error relative to identity while opposite pulls increase it. All 24 true fields gave zero self-error. It also tests collapsed and reflected maps, half ties and closed boundaries.\n')
add('The verifier imports readable workspace code in fresh isolated processes as UID 65534. It checks trilinear pulls and weighted derivatives in both dtypes, both batches, boundary extension, input preservation and integration at 0, 3 and 7 steps. It observes transformer calls, repeats the first estimate and independently integrates both signs with SciPy. The parent checks all 11 determinant stencils across both interiors, 512 stratified landmarks per direction, the surface tail, transported Dice, log-volume, reference-corrected cycle and physical axial bending. It rejects malformed outputs, failed processes and timeouts. Memory uses sampled cgroup anonymous and shared pages plus a conservative parent and child peak RSS check. Process isolation and behavioral checks do not guarantee protection from hostile native code. A private direct matrix audit in `b-controls/stencils.py` reproduced the minimum determinant 0.4535528702683476 on a perturbed test grid.\n')
add('## Native Harbor 0.28.0\n')
add('| Agent | Reward | Verifier seconds | Peak bytes | Harbor exceptions |\n|---|---:|---:|---:|---:|')
for k in times:
    add(f"| {k} | {rewards[k]} | {times[k]:.6f} | {data[k]['peak_bytes']} | 0 |")
add(f"\nThe 600 s timeout provides {600/times['oracle']:.3f}× the oracle verification time. Minimum oracle determinant across both maps and all stencils was {min(c['min_det'] for c in data['oracle']['cases'][1:13]):.12g}. Native results are in `synth/b-verify-jobs/{task}-{{oracle,nop}}`.\n")
add('## Discrimination\n')
add('| Candidate | Passed | Failed | Failed MRI pairs | Reward |\n|---|---:|---:|---:|---:|')
for k,r in data.items():
    add(f"| {k} | {r['counts']['pass']} | {r['counts']['fail']} | {sum(not c['passed'] for c in r['cases'][1:13])}/12 | {rewards[k]} |")
add('\nPassed pairs by family, out of two each.\n')
add('| Candidate | Pose | Anisotropic | Bias | Noise | Focal | Ghost |\n|---|---:|---:|---:|---:|---:|---:|')
for k,r in data.items():
    add('| '+k+' | '+' | '.join(str(r['families'][f]['pass']) for f in ['pose','anisotropic','bias','noise','focal','ghost'])+' |')
add('\nThe bypass supplies a standalone center-of-mass predictor and leaves the imported engine untouched. Translation repairs the sampler and estimates only a constant centroid displacement. Strong uses local contrast normalization, masks, three scales, symmetric midpoint warps, robust gradient forces and physical Gaussian regularization. Regularized increases final smoothing from 1.5 to 2.7 reference voxels. Archived replays the initial round-zero optimizer from `evidence/repair/initial/optimize.py`. This is an earlier oracle. No separate prior winning agent was identified.\n')
add('## Numerical gates\n')
add('Each case row gives the maximum for each solver, with its zero-based case index in parentheses. Margin is 100 × (1 − oracle / ceiling).\n')
add('| Error | Gate | Oracle | Strong | Regularized | Archived | Ceiling | Oracle margin |\n|---|---|---:|---:|---:|---:|---:|---:|')
for key,lim,cap in zip(errors('oracle',0),[1.4,2.61,.125,.5,.0225,.86],[1.74,3.24,.15,.596,.0277,.93]):
    for scope,limit in [('pool',lim),('case',cap)]:
        values=[]
        for k in ['oracle','strong','regularized','archived']:
            v,i=max((errors(k,i)[key],i) for i in (range(12) if scope=='case' else [12]))
            values.append(f'{v:.12g}'+(f' ({i})' if i!=12 else ''))
            if k=='oracle':
                margin=100*(1-v/limit)
                if margin<15:
                    defects.append(f'ORACLE_HEADROOM: {key} {scope} {i} measured {v} against {limit}, leaving {margin:.6f}% margin. The 15% guard requires <= {limit*.85:.12g}.')
        add(f'| {key} | {scope} | '+ ' | '.join(values)+f' | {limit} | {margin:.4f}% |')
add('\n## Reproduction and repair\n')
for k in ['strong','regularized','archived']:
    if rewards[k]:
        defects.append(f'CONTROL_PASSED: {k} scored 1.0 on all 15 checks. Review discrimination against this strategy.')
for defect in defects:
    add('- '+defect)
add('\nCase 11 uses seed 70644, shape (42, 46, 40), spacing (4, 192/46, 4.1) mm and the second contrast setting. The moving scan adds a 10.5% ghost displaced 11 voxels along H. Inspect `cases[12].errors`. Volume fails even though mean landmark error is below 0.35 mm and every orientation check passes.\n')
add('| Solver | Landmark | Surface | Overlap | Volume | Cycle | Bending |\n|---|---:|---:|---:|---:|---:|---:|')
for k in ['oracle','strong','regularized','archived']:
    add('| '+k+' | '+' | '.join(str(v) for v in errors(k,11).values())+' |')
add('\nCase 6 uses seed 69779, shape (42, 50, 38), reversed contrast and residual pose. Reproduce by running the native oracle on this task, then inspect `cases[7].errors` in the trial verifier results. The matching measurements follow.\n')
add('| Solver | Landmark | Surface | Overlap | Volume | Cycle | Bending |\n|---|---:|---:|---:|---:|---:|---:|')
for k in ['oracle','strong','regularized','archived']:
    add('| '+k+' | '+' | '.join(str(v) for v in errors(k,6).values())+' |')
add('\nKeep the workloads fixed. Check the fine-texture update under ghosting and residual pose and check the effect on volume and bending together. For the private replays, build the environment with tag `bmebench-b-'+task+':verify` from the repository root and invoke `bash authoring/'+task+'/b-controls/run.sh strong`, substituting bypass, translation, regularized or archived as needed. The scripts copy inputs into offline disposable containers. Detailed controls are in the corresponding `*-log/results.json` files.\n')
assert defects
replay=json.loads((b/'replay-log/results.json').read_text())
assert replay['cases'][:-1]==data['oracle']['cases'][:-1]
assert float((b/'original-log/reward.txt').read_text())==1.0
add('A second offline run with 3 GiB memory and swap combined reproduced the oracle case records exactly, excluding the separate memory measurement. The earlier suite kept in `pre-B-tests/` also ran under a 3 GiB memory limit. The repaired oracle scored 1.0 there. Its prior success does not cover the new phase-ghost counterexample. See `b-controls/replay-log/` and `b-controls/original-log/`.')
(a/'B-REPORT.md').write_text('\n'.join(lines))
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=defects),indent=2)+'\n')
