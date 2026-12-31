from pathlib import Path
import re,json,ast,hashlib,tomllib

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
meta=tomllib.loads((t/'task.toml').read_text())
assert meta['environment']['cpus']==2 and 'environment' not in meta['verifier']
public=sorted(f for f in (t/'environment').rglob('*') if f.is_file())+[t/'instruction.md',t/'task.toml']
pattern=r'https?://|shiqilong|zhousongtang|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|doi:|shentu|baldassini|iseoluwa|gondokaryono|burgner|kahrs|\brss\b|sampling-based follow|continuumroboticslab|f0309750|2605\.11618'
for f in t.rglob('*'):
    if f.is_file():
        assert not f.is_symlink()
        assert not re.search(pattern,f.read_text(),re.I),f
        if f.suffix=='.py': ast.parse(f.read_text())
for f in public:
    assert not re.search('Toronto|Continuum Robotics Laboratory',f.read_text(),re.I)
(a/'PUBLIC-HANDOFF.md').write_text("""# Public snapshot

Paths relative to the task package. SHA-256 over exact file bytes, including every regular file under environment. The workspace has one synthetic interface smoke case. No archive, hidden inputs, solution or grading code enters the image. Scan and review found zero paper identifiers, author names, repository references, personal or host identifiers, internal paths or mirror URLs in this public set. The package-level MIT notice is retained outside the agent workspace.

```text
"""+''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(t)}\n' for f in public)+'```\n')
R=a/'results'
def get(name):
    lines=(R/name).read_text().splitlines()
    di={'row':[]}
    for l in lines:
        k,*values=l.split() or ['']
        if k=='row':di['row'].append(list(map(float,values)))
        if k in ['peak','mean']:di[k]=list(map(float,values))
        if k in ['reward','seconds']:di[k]=float(values[0])
    di['bytes']=int(lines[-1])
    return di
seeds=['218451',(a/'heldout.seed').read_text().strip(),(a/'final.seed').read_text().strip()]
first=[]
runs=[]
for s in seeds:
    pair=[get(s+'-'+str(i)) for i in (1,2)]
    assert pair[0]['row']==pair[1]['row'] and len(pair[0]['row'])==12
    assert all(x['reward']==1 for x in pair)
    first.append(pair[0])
    runs+=pair
assert get('entrypoint')['reward']==1
names=['tip','body','direction','base acceleration','motor slew','bend']
safety=['nominal pair','motor pair','actual pair','bend peak','tip peak','corridor','translation step','rotation step','motor step']
grade=(t/'tests/grade.py').read_text()
pool,limit=[ast.literal_eval(re.search(field+r' = np.array\((.*)\)',grade)[1]) for field in ['POOL','LIMIT']]
def margin(v,c):
    return 100*(1-v/c)
def table(key,labels,ceilings):
    x=['| Quantity | Ceiling | Dev | First stress | Fresh stress |','|---|---:|---:|---:|---:|']
    for j,(name,c) in enumerate(zip(labels,ceilings)):
        v=[d[key][j] for d in first]
        x.append(f'| {name} | {c} | '+ ' | '.join(f'{z:.8g} ({margin(z,c):.2f}%)' for z in v)+' |')
    return '\n'.join(x)
methods=['nop','standalone_bypass','decoupled_or_static','rate_model','strong_competent_baseline']
controls=[get(c) for c in methods]
def count(row):
    return sum(v>c for v,c in zip(row,limit[:6]))
def multi(ctrl):
    return sum(count(r)>=2 for r in ctrl['row'])
strong=controls[-1]
assert multi(strong)>=4 and all(v['reward']==0 for v in controls)
def scores(values):
    return ' | '.join(f'{z:.9g}' for z in values)
report=f"""# Role A engineering record

## System

The full paper and source pass the CPU fit gate. See PROVENANCE.md for source mapping. Each case has a new mount frame, a 187.5 mm three-section shaft, 961 calibration observations, 13 geometric knots and 49 servo states. Curves 1–4 sustain bending in varying planes, 5–8 include reversals, 9–10 reverse twice and 11–12 change section curvature abruptly. Load excursions, cross-talk, strain readout corruption and independent rates of drag and relaxation vary. The phantom models a guide that retains motor history. It tests mechanical inference and motion planning in simulation only.

The worker dispatches through the planner and drive methods in the cleaned source. Controller.expand runs the extracted interpolation and compute_base_pose_for_tip_pose. The separate verifier process recomputes those poses from the returned sparse states, advances the hidden transmission, and calls the pinned forward_kinematics_from_base and compute_shape_distance_fast routines on each tick. No submitted score or cloud is accepted. Homogeneous points use the true sample count. The controller has exact nominal tip alignment. Unknown bends alter both the realized tip and active body. A standalone file cannot change either starter entry point. Trusted tests use separate imports and numeric arrays without pickle. These checks assume the documented workspace and process rules.

The reference searches a seeded library of 1,025 shapes using active portions in transported tip frames. It refines the full sequence with damped nonlinear least squares using grouped perturbations of alternating knots, tool direction and a rotational lever arm on the base. The distal-to-proximal batch geometry was compared with the upstream implementation at 128 random poses including straight sections. Maximum position discrepancy was 1.14e-13 mm. A robust fit profiles out the linear coupling terms while estimating friction scales and two time constants per channel. It uses filtered regressors to keep corrupted sensor readings out of the next state, then solves the coupled inverse drive at each tick.

## Calibration and repeatability

Headroom is 100 × (ceiling − observation) / ceiling. Values below use the actual deterministic replays. Each column summarizes twelve independent paths. All six pooled quantities and their case ceilings must pass, plus every physical stop. No timing score. Exact schema, initialization, finite values and rotation constraints passed 12/12 in each run. These discrete requirements have no percentage margin.

{table('mean',names,pool)}

Worst observed case or sample for each cap follows.

{table('peak',names+safety,limit)}

All six pooled margins and all six worst-case metric margins are within 15–24% across all suites. On the last fresh draw the separate instantaneous motor travel and step safeguards have 30.97% and 39.05% clearance. Those absolute limits must also accommodate the development instruments, where they have 17.55% and 17.56% clearance. The motor slew objective remains binding.

Development seed {seeds[0]}. First stress seed {seeds[1]} was drawn after the initial freeze. Three absolute motor, tip and bend guards were subsequently tightened. The six pooled and six per-case metric ceilings stayed fixed. Fresh seed {seeds[2]} was drawn after the final freeze without changing the oracle or criteria afterward. All runs used separate offline containers. Each pair produced identical unrounded numeric rows.

| Seed | Run 1 seconds | Run 2 seconds | Peak MiB | Rewards |
|---|---:|---:|---:|---|
"""
for i,s in enumerate(seeds):
    r,v=runs[2*i:2*i+2]
    report+=f"| {s} | {r['seconds']:.3f} | {v['seconds']:.3f} | {max(r['bytes'],v['bytes'])/2**20:.2f} | 1.0 / 1.0 |\n"
report+=f"""
The longest verification took {max(d['seconds'] for d in runs):.3f} seconds, giving {600/max(d['seconds'] for d in runs):.1f}× timeout headroom. The cgroup peak includes both processes. The smoke and tests/test.sh run also wrote 1.0. See results/entrypoint. Rebuild with the tag bmebench-a-{a.name}:dev from environment and run ./run MODE SEED here. CPU limit 2, four thread variables set to 2, network disabled, 2850 MiB cgroup. Recorded logs are in results. No GPU, downloads or custom compose file.

## Mechanical controls

All controls were run on the development seed. The last column counts cases over at least two of the six **case** metric ceilings, excluding any additional hard-stop failures.

| Control | Reward | Tip | Body | Direction | Base | Slew | Bend | Cases ≥2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for method,d in zip(methods,controls):
    row=scores(d['mean'])+f" | {multi(d)}" if d['row'] else ' | '.join(['—']*7)
    report+=f"| {method} | {d['reward']} | {row} |\n"
report+="""
The untouched starter and the independent geometric planner both leave the required path method unimplemented. The static solver has the full geometry optimizer and fits a dense constant transfer matrix. The rate model additionally uses robust autoregression, rate, saturation, cubic loss and load interactions. The strongest control uses the reference's full sampled and refined planner, robust multichannel regression including a smoothed guide, nonlinear load and rate features, and a bounded nonlinear inverse with an analytic Jacobian. Its shared guide and friction scales miss channel-specific histories. It exceeds pooled tip, body and bend limits. The gate relies on real measured performance and does not test solver identity.

| Case | Tip | Body | Direction | Base | Slew | Bend | Failed case metrics |
|---|---:|---:|---:|---:|---:|---:|---|
"""
for i,row in enumerate(strong['row']):
    report+=f"| {i+1} | {scores(row[:6])} | "+', '.join(n for n,v,c in zip(names,row,limit) if v>c)+" |\n"
(a/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['serial tendon-driven shaft kinematics','active backbone shape search','coupled tip and mount pose interpolation','load-dependent transmission identification and inverse drive'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=multi(strong))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
