import json,hashlib,re,sys,statistics
from pathlib import Path
a=Path(__file__).resolve().parent
s=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/a.name
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def audit():
    pub=sorted([*t.joinpath('environment').rglob('*'),t/'instruction.md',t/'task.toml'])
    forbidden=r'(?i)REALM|percyance|Peicheng|Zhenyu|Runze|Lin Du|1741-2552|2605\.14867|journal of neural|arxiv|biorxiv|doi:|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun'
    for path in t.rglob('*'):
        if path.is_file():
            assert not path.is_symlink()
            assert path.suffix not in ('.zip','.gz','.pyc')
            assert not re.search(forbidden.encode(),path.read_bytes()),path
    summary='''# Public handoff

SHA-256 paths relative to task root. Public files consist of the following complete manifest. The Docker context contains only the environment entries. The single smoke invocation checks import, tensor shapes and finite values.

No identifying publication text, author credit, identifiers, repository link, local account or host, absolute shared path or mirror URL was found in task contents. Inspected the cleaned source and scanned the full tree including raw weight bytes. The flat little-endian float32 file has no archive headers, metadata or names. No archives or symlinks ship. Keep this file, experiment logs and source references private.

```text
'''
    (a/'PUBLIC-HANDOFF.md').write_text(summary+''.join(f'{sha(p)}  {p.relative_to(t)}\n' for p in pub if p.is_file())+'```\n')

audit()
if 'audit' in sys.argv: quit()
grade=(t/'tests/grade.py').read_text()
def arr(k):
    return json.loads(re.search(k+r' = np.array\((.*)\)', grade)[1])
limits,caps=arr('LIMITS'),arr('CAPS')
def extract(name):
    lines=(a/(name+'.log')).read_text().splitlines()
    d={z.split()[0]:z.split()[1:] for z in lines if z.strip()}
    rows={z.split()[0]:list(map(float,z.split()[1:7])) for z in lines if ' elapsed ' in z}
    return dict(rows=rows,reward=d['reward'][0],peak=int(d['peak'][0])/2**30,mean=list(map(float,d.get('mean',[]))),mx=list(map(float,d.get('max',[]))),runtime=float(d['mixed'][-1]) if rows else 0)
dev,repeat,blind,check=[extract(n) for n in ('dev1','dev2','fresh1','fresh2')]
names=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
controls=list(map(extract,names))
assert dev['rows']==repeat['rows'] and blind['rows']==check['rows']
assert all(r['reward']=='1.0' and len(r['rows'])==12 and r['runtime']<=120 and r['peak']<3 for r in [dev,repeat,blind,check])
assert all(r['reward']=='0.0' for r in controls)
metrics=['Missing','Live','Feature','Motor','Slow','Change']
def fails(row,cap):
    return [m for m,x,c in zip(metrics,row,cap) if x>c]
def val(row):
    return ' | '.join(f'{v:.7f}' for v in row)
def margin(x,b):
    return 100*(1-x/b)
def lock(k,b):
    lines=[]
    for i,m in enumerate(metrics):
        x,y=dev[k][i],blind[k][i]
        lines.append(f'| {m} | {b[i]} | {x:.7f} | {margin(x,b[i]):.2f}% | {y:.7f} | {margin(y,b[i]):.2f}% |')
    return '\n'.join(lines)
table='| Axis | Limit | Dev | Margin | Fresh | Margin |\n|---|---:|---:|---:|---:|---:|\n'
report='''# Role A engineering report

## System

The task extends the causal deployment problem in §5 to degrading electrodes. It uses 100 Hz, 96-contact intracortical fields and velocity on a shared clock. Minimum-jerk pulses drive directional populations with distributed leads and delays, along with speed, slow cortical fields, modulated rhythms, spatial mixing and local noise. Each calibration uses eight intact five-second windows. Six independent held-out lanes run for 500 ticks per regime. There are 36,000 test frames and 3,456,000 contact readings. Contamination varies within windows and includes correlated gain drift, bank polarization transients, shared pickup, held values, isolated bursts and missing blocks. These are synthetic deployment stress tests. They do not validate clinical safety.

The two stage workers receive numeric frames through separate synchronous pipes. A response commits before the next frame is sent. Only the probe sees calibration kinematics. Only restored test fields reach the probe. No training convergence or timing score is involved. Both submission sites are extensions of cleaned upstream modules. Fixed source prefixes, support files and learned parameters are digest checked. The scoring process compiles only the pinned prefixes. The neural lock runs the actual ten-layer distilled causal encoder and released tokenizer on two seeded complete windows per session, paired with intact counterparts. The other five locks cover every window. The upstream per-axis coefficient of determination is called on all movement outputs. Private parity.py checked the 4,857,365 exported scalars and an entire 500-frame output against the original model, then changed frames 251 through 499 and verified an identical prefix. See PROVENANCE.md for the weight origin and adaptation boundaries.

The reference fits a calibration subspace, a four-lag transition and innovation precision. An iteratively reweighted joint fit estimates neural coordinates, global pickup and bank offsets under a changing observation matrix. Bounded residuals update per-contact gain, offset and trust. The readout uses the upstream within-window past_context on calibrated coordinates. It learns velocity, speed and derivatives together and couples speed-dependent shrinkage to an increment predictor. The derivative tracking was introduced after the initial control failed only on low-speed error. Seed 5693028 was used as a second calibration check. Before the final independent run we tightened the limits for live evaluation without changing the algorithm or generator. The calibration logs retain the earlier thresholds.

## Two independent locks

Margins use 100 × (limit − measured) / limit. The first table compares unweighted session means, the second compares the largest individual error per axis. Structural requirements are exact and have no percentage tolerance.

'''+table+lock('mean',limits)+'\n\n'+table+lock('mx',caps)+'\n'
report+='''

Five of six pooled axes fall inside 15–24% on both suites. All six do on development. The fresh feature loss has 24.74% pooled margin and its secondary cap has 30.94% margin. The fresh motor cap has 24.25%. The tighter lock on each axis is the smaller of the two margins. The widest such margin is 24.74%. The feature cap binds on development at 15.45%. Tightening it to force a 24% margin on the fresh maximum would leave only about 7% on development. We retained it to protect the 15% floor and did not fit the limits to the last seed. In particular the cap applies to each individual session and the mean cannot be used to excuse a broken regime.

All four oracle runs passed the two changed suffix checks, fixed file digests, 12/12 complete sessions, 6,000 synchronous calls per stage, shapes, finiteness and component bounds (6 field, 5 velocity). No safety violation is permitted. The single smoke check has no accuracy threshold. Contract audit covered zero-based synchronous frames, per-window reset, calibration scaling, reference, no padding contacts, initial context, lane order, exact thresholds and the inclusive slow boundary. No ranking or ties occur.

## Control evidence

| Control | Reward | Pooled breaches | Sessions failing any cap | Sessions failing multiple caps |
|---|---:|---|---:|---:|
'''
for name,r in zip(names,controls):
    counts=[len(fails(row,caps)) for row in r['rows'].values()]
    multi=sum(n>=2 for n in counts)
    details=', '.join(fails(r['mean'],limits)) if counts else 'Unchanged starter'
    report+=f"| {name} | {r['reward']} | {details} | {sum(n>0 for n in counts) if counts else '—'} | {multi if counts else '—'} |\n"
assert multi>=4
report+='''
The standalone control adds a median-referenced ridge decoder outside the required modules. The static control uses intact spatial covariance, projection and instantaneous ridge. The strong control learns signal rank from calibration, fits an autoregressive three-lag predictor, excludes missing and stuck contacts, jointly estimates common offset and latent coordinates with five Huber reweightings and a regularized innovation prior, then uses an eleven-frame causal ridge probe with left edge replication. All controls are retained under a-controls. These control experiments measure discrimination, not a live frontier agent pass rate.

| Strong control | Missing | Live | Feature | Motor | Slow | Change | Individual breaches |
|---|---:|---:|---:|---:|---:|---:|---|
'''
for key,row in controls[-1]['rows'].items():
    report+=f"| {key} | {val(row)} | {', '.join(fails(row,caps)) or 'none'} |\n"
for c in controls[-2:]:
    report+=f"| {('Strong' if c is controls[-1] else 'Static')} pooled | {val(c['mean'])} | {', '.join(fails(c['mean'],limits))} |\n"
report+='''

## Reproducibility

Built the required dev image from the ARM64 base and used the private run wrapper with two CPUs, thread limits, 3 GiB cgroup, no network and no GPU. Harbor 0.28.0 parsed the task. The independent suite uses a different seed for calibration, targets, sensing, faults and feature-audit samples. Both runs of a suite use the same seed. All twelve rows agree exactly between repeats on each suite. Logs give unrounded errors, elapsed time through the last score and cgroup peak bytes.

| Run | Reward | Seconds through last score | Timeout factor | Peak GiB |
|---|---:|---:|---:|---:|
'''
for name,r in zip(['dev1','dev2','fresh1','fresh2'],[dev,repeat,blind,check]):
    report+=f"| {name} | {r['reward']} | {r['runtime']} | {600/r['runtime']:.1f}× | {r['peak']:.3f} |\n"
report+='\nDev seed '+re.search(r'SEED = (\d+)',grade)[1]+', fresh seed '+re.search(r'SEED = (\d+)',(a/'blind/grade.py').read_text())[1]+'. Run ./run oracle for dev and ./run oracle "$PWD/blind" for fresh after rebuilding.\n'
report+='\n### Deployment checks\n\n'
report+=f"Image bmebench-a-{a.name}:dev built as {(a/'image.log').read_text().strip()}. Scripts verify_public.py and report.py check the public hashes and contract thresholds. The verifier timeout factor is measured to the last scored window. Process teardown and Docker startup are excluded.\n"
report+='\n### Per-session reference results\n'
for tag,values in [('Dev',dev),('Fresh',blind)]:
 report+=f'\n| {tag} | Missing | Live | Feature | Motor | Slow | Change |\n|---|---:|---:|---:|---:|---:|---:|\n'
 for key,row in values['rows'].items():
    report+=f"| {key} | {val(row)} |\n"
print(lock('mean',limits),lock('mx',caps),multi,sep='\n')
(a/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['Causal multichannel field recovery under time-varying electrode failure','Released distilled state-space encoder representation fidelity','Calibrated streaming planar velocity and increment estimation'],wrong_controls_failed=4,strong_baseline_failed_regimes=multi)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
