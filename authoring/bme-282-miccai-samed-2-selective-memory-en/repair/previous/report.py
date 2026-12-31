from audit import a,t,s
import re, json, hashlib
labels=['wall Dice loss','tail mm','cavity area','wall area','motion mm/frame']
ceil=[.076,1.36,.0153,.061,.297]
cap=[[.094,1.55,.023,.077,.355]]*11+[[.101,1.74,.024,.080,.355]]
def data(key):
    lines=(a/(key+'.log')).read_text().strip().splitlines()
    reward=float(lines[-2])
    mem=int(lines[-1])
    values=[[float(x) for x in v.split()] for v in re.findall(r'^\d+ \[([^\]]+)\]', '\n'.join(lines),re.M)]
    if not values:
        return reward,mem,None,None,None
    assert len(values)==12
    sec=float(next(l for l in lines if l.startswith('pool ')).split()[-1])
    pooled=[sum(row[i] for row in values)/12 for i in range(5)]
    return reward,mem,values,pooled,sec
runs={k:data(k) for k in ('formal-2','formal-1','99047823-1','99047823-2')}
dv=list(runs.values())[0]
fr=list(runs.values())[2]
assert all(v[0]==1 and v[-1]<=120 and v[1]<=3*1024**3 for v in runs.values())
assert dv[2]==runs['formal-1'][2] and fr[2]==runs['99047823-2'][2]
lines=[]
p=lines.append
p('''# Round 0 engineering report

## Fit and implementation

The official code has a separable temporal residual block and nonparametric memory operations. The latter are central to the contribution and require no model parameters. The cleaned ARM64 task runs both on CPU, using analytic projection weights instead of trained features. It isolates the inference problem from the full checkpoint workflow. See PROVENANCE.md for original paths, equations, license and omissions. No patient scans, offline weights, stochastic fitting or GPU slot.

For each of 120 independent studies the verifier sends only the current acquisition, cardiac phase and proposal to the worker and waits for its 96 float32 radii before releasing the next observation. At frame 0 the prompt is exact. The 3-D filter consumes the previous and current polar magnitude images. Flattened image features drive the real bank's confidence and cosine read with stable top-three gathering. Positions and contour features travel together through the upstream gather and reshape. The first eight writes fill storage. The remaining writes use normalized mask similarity and the in-place comparison, removal and append path. The scorer checks fixed portions of both modules and the entire driver against private digests. A separate program cannot supply predictions. Hook purity is an explicit contract, not a sandbox guarantee.

The reference preserves the prompt, prioritizes recent motion and recurrent phase, and discounts redundant, stale and lower-quality traces during replacement. It combines motion prediction with local normal flow from the temporal channel, signed edge evidence, and a periodic deformation fit relative to the stored anatomy. The joint partial-volume fit eliminates nuisance tissue intensities and downweights profile outliers. It allows departures from local wall area conservation. Excessive regularization suppresses genuine thickening and motion, while edge-only updates are easily distracted by papillary muscle and extracardiac interfaces.

The hidden generator uses a contracting noncircular blood pool, regional hypokinesis, variable wall thickening, residual origin motion, slice migration, partial volume, local attenuation, receive-field variation, displaced replicas, magnitude noise, and correlated proposal errors. Regimes 0–11 emphasize reference motion, thin wall, hypertrophy, dilation, regional dysfunction, slice migration, blur, noise, dropout, low external contrast, papillary intrusion, and combined motion artefacts respectively. These are synthetic imaging tests, with no claim of clinical validation.

## Verification

The final task image was built from the prescribed base with the mandated development tag. Private script `run` mounts tests and one solution read-only and invokes fresh containers with two CPUs, the four thread limits set to two, no network and a 3 GiB cgroup limit. Default runs use /tests/test.sh. The fresh suite calls the identical grader with only the seed overridden. Each execution starts with a clean installation. Seed 372401 is the fixed benchmark. A separate calibration check used 151558. Seed 99047823 was held out when fixing the reference and thresholds. The two repeats per suite agree on all 60 printed losses at 12 decimal places. A prior invocation against an older image during rebuild was rejected by the digest check and excluded. Only completed-image measurements follow.

|Suite, run|Reward|Grading seconds|600 s factor|Peak MiB|
|---|---:|---:|---:|---:|''')
for key,(reward,mem,v,pool,sec) in runs.items():
    p(f'|{key}|{reward:.1f}|{sec:.2f}|{600/sec:.2f}×|{mem/2**20:.1f}|')
p('''
Peak is the container memory. Grading time covers generation, inference and scoring. GPU usage is zero. Headroom is 100 × (1 − loss / ceiling). For each regime lock the binding value is the largest ratio over regimes, accounting for the distinct compound-stress ceiling.

|Axis|Pool ceiling|Dev pool|Margin|Fresh pool|Margin|Dev tightest regime, margin|Fresh tightest regime, margin|
|---|---:|---:|---:|---:|---:|---:|---:|''')
for i,name in enumerate(labels):
    def worst(run):
        ratio,j=max((row[i]/cap[j][i],j) for j,row in enumerate(run[2]))
        return f'{j}, {(1-ratio)*100:.2f}%'
    def val(run):
        x=run[3][i]
        return f'{x:.7f}|{(1-x/ceil[i])*100:.2f}%'
    p(f'|{name}|{ceil[i]}|{val(dv)}|{val(fr)}|{worst(dv)}|{worst(fr)}|')
p('''
Both suites have zero geometry or interface violations, all 3,840 scored frames present and all 60 regime checks passed. Discrete limits allow no failures. The engine bounds the bank at eight and reads at three. Runtime and memory are resource guardrails.

## Negative controls

The no-op leaves the workspace untouched. The standalone implementation is a separate proposal-guided signed-gradient tracker. Neither implements the required decoder. The static control performs independent smooth edge searches near the proposals and uses default bank operations. The strong control shares the reference bank policy. It uses a motion and phase prior, three scales of signed-gradient posterior estimation, uncertainty weighting and a coupled periodic 96-variable linear system with a local area-derived thickness target. It checks the same output geometry. All controls live in a-controls/.

|Control|Reward|Pooled losses in contract order|Pooled misses|Regimes missing ≥2|Peak MiB|
|---|---:|---|---:|---:|---:|''')
for key in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    reward,mem,values,pool,sec=data(key)
    assert reward==0
    if values:
        misses=[[labels[i] for i,x in enumerate(row) if x>cap[j][i]] for j,row in enumerate(values)]
        n=sum(len(row)>=2 for row in misses)
        count=sum(x>lim for x,lim in zip(pool,ceil))
        losses=', '.join(f'{x:.7f}' for x in pool)
    else:
        n=count='—'
        losses='No decoder output'
    p(f'|{key}|{reward:.1f}|{losses}|{count}|{n}|{mem/2**20:.1f}|')
assert n>=4 and count>=2
p('\n|Strong control regime|Losses in contract order|Missed ceilings|\n|---|---|---|')
for j,row in enumerate(values):
    p('|'+str(j)+'|'+', '.join(f'{x:.7f}' for x in row)+'|'+(', '.join(misses[j]) or 'none')+'|')
p('''
Per-run logs sit alongside this report. The controls demonstrate discrimination against these implementations. No blind frontier-agent trial was performed by Role A. The handoff manifest covers the public tree. The fixed paths, angular wrap, radial sampling and sector convention, frame zero, precision, read/write timing, ties and all hard and continuous gates are specified in CONTRACT.md.''')
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(l for l in lines if l.startswith('|')))
for run in (dv,fr):
    assert all(.15 <= 1-x/c <= .24 for x,c in zip(run[3],ceil))
assert all(v[0]==1.0 for v in runs.values())
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['causal 3-D convolutional temporal adapter','confidence and image similarity retrieval','contour similarity and confidence gated memory replacement','coupled endocardial and epicardial cine segmentation'],wrong_controls_failed=4,strong_baseline_failed_regimes=n)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
