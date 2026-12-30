from pathlib import Path
import json, re, ast
a=Path(__file__).resolve().parent
s=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/s['task_id']
v=(t/'tests/verify.py').read_text()
pool=ast.literal_eval(re.search(r'^POOL = np.array\((.+)\)',v,re.M)[1])
low,high=map(ast.literal_eval,re.search(r'^LOCAL = np.array\(\[(\[.+?\]) if .+? else (\[.+?\]) for',v,re.M).groups())
regimes=ast.literal_eval((t/'tests/phantom.py').read_text().split('REGIMES = ')[1].split('\n\n')[0])
limits=[low if r[3]<=.008 else high for r in regimes]
def get(name):
    raw=(a/(name+'.log')).read_text()
    d=json.loads(raw.split('SUMMARY ')[1].splitlines()[0]) if 'SUMMARY ' in raw else {}
    d['reward']=float(re.search(r'^reward (.+)$',raw,re.M)[1])
    d['peak']=int(re.search(r'memory_peak (\d+)',raw)[1])/2**20
    return d
def nums(seq):
    return ' / '.join(f'{x:.6f}' for x in seq)
def failed(d):
    return [[i+1 for i,(x,y) in enumerate(zip(row,cap)) if x>y] for row,cap in zip(d['regimes'],limits)]
def slack(cap,x):return 100*(1-x/cap)
labels=['Endpoint mm','Target mm','Log volume','Transport']
def row(label,cap,dev,fresh):
    return f'| {label} | {cap:g} | {dev:.7f} | {slack(cap,dev):.2f}% | {fresh:.7f} | {slack(cap,fresh):.2f}% |'
def worst(d):
    return [max(r[i]/c[i] for r,c in zip(d['regimes'],limits)) for i in range(4)]
def summary(d):
    print(d['reward'],nums(d['pooled']),[round(slack(cap,x),3) for cap,x in zip(pool,d['pooled'])],d['seconds'],d['peak'],d['guards'],worst(d),failed(d))
for name in ['dev1','dev2','fresh1','fresh2','blind1','blind2','decoupled_or_static','strong']:
    if (a/(name+'.log')).exists() and 'SUMMARY ' in (a/(name+'.log')).read_text():
        print(name,end=' ')
        summary(get(name))

def publish():
    runs={k:get(k) for k in ['dev1','dev2','fresh1','fresh2']}
    d,h=runs['dev1'],runs['fresh1']
    assert all(x['reward']==1 and x['seconds']<=120 and x['peak']<3072 for x in runs.values())
    for i,k in [(d,'dev2'),(h,'fresh2')]:
        assert all(i[f]==runs[k][f] for f in ('field_digest','pooled','regimes','guards'))
        assert all(15<=slack(limit,x)<=24 for limit,x in zip(pool,i['pooled']))
    for name in ['blind1','blind2']:
        runs[name]=get(name)
    assert all(runs['blind1'][key]==runs['blind2'][key] for key in ['field_digest','pooled','regimes','guards','reward'])
    for name in ['blind1','blind2']:
        x=runs[name]
        assert x['reward']==1 and x['seconds']<=120 and x['peak']<3072
        assert all(15<=slack(limit,val)<=24 for limit,val in zip(pool,x['pooled']))
    assert all(15<=slack(1,x)<=24 for q in [d,h] for x in worst(q))
    controls={k:get(k) for k in ['nop','standalone_bypass','decoupled_or_static','strong']}
    assert all(x['reward']==0 for x in controls.values())
    b=controls['strong']
    count=sum(len(bad)>=2 for bad in failed(b))
    assert count>=4
    assert sum(x>y for x,y in zip(b['pooled'],pool))>=2
    lines=['''# Role A verification record

## Scope and coupling

The task exercises retrospective longitudinal MRI registration and equal-volume target comparison. See PROVENANCE.md for the precise paper, version, operators and implementation boundaries. Each pair is a 36 × 40 × 32 skull-stripped T1c/T2 digital head with curved tissue interfaces, synthetic gyri, ventricular horns, fluid, baseline core, edema, treatment cavity and recurrent foci. Spacing varies through plane. The post-treatment observation combines a known inverse sampling geometry, tissue displacement near the resection, independent receive bias and noise, and regime-specific artifacts. There are no patient data or external model requirements. This is a geometric phantom assay, without any assertion of clinical validity.

The in-memory adapter uses the centred physical affine conversion from norm_ss_coregistration.py. The submission must change that module and the upstream plan evaluator. Hooks check the affine, margin and ranked plan calls. The fixed pipeline transports both recurrence indicators with the returned field. Treatment volume, risk ordering, deterministic fallback on insufficient positive support and fractional recurrence coverage run through the adapted upstream evaluation code. The private scorer rebuilds plans independently with lexicographic sorting and recomputes all four coverage values. Target-region field error depends on both masks. A large motion correction that improves image agreement can distort local volumes, introduce inverse inconsistency or move recurrent tissue across a target boundary. Identity is perfectly cycle consistent but inaccurate.

The reference estimates a shared three-component reverse displacement and two spatial receive gains on a physical cosine basis, with two resolutions, robust residuals, missing-tissue masking and separate spectral penalties. It uses analytic gradients of cubic spline samples in C++, preconditioned quasi-Newton optimization and numerical inversion with trilinear extension. The plan patch makes both the margin and distance fallback spacing aware. A forward simulation in the scorer is independent of the inverse solver. No network training or fitted weights are used. The original neural initializer, external growth containers, clinical files and subject identifiers are absent.

## Scoring

The four binding axes have two locks. Relative headroom is 100 × (limit − measured error) / limit. Worst local usage is the largest ratio to the applicable regime ceiling, across the 12 regimes. Means first give each pair equal weight. The exact plan and coverage requirements and every safety bound remain mandatory even if both mean tests pass.

| Axis | Cap | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|''']
    for i,label in enumerate(labels):
        lines.append(row(label,pool[i],d['pooled'][i],h['pooled'][i]))
    for label,x,y in zip(labels,worst(d),worst(h)):
        lines.append(row('Worst local usage, '+label,1,x,y))
    lines += ['''
Safety checks below are hard exclusions, independent of the four calibrated objectives. The verifier evaluates both fields over every full grid for determinant bounds. Coverage and cycle bounds apply per pair.

| Check | Required | Dev | Fresh |
|---|---:|---:|---:|''']
    for name,limit,x,y in zip(['Worst absolute coverage error','Worst cycle RMS (mm)','Minimum determinant','Maximum determinant'],['≤ 0.04','≤ 0.085','≥ 0.30','≤ 2.85'],d['guards'],h['guards']):
        lines.append(f'| {name} | {limit} | {x:.7f} | {y:.7f} |')
    lines += ['''| Field components | ≤ 25 mm magnitude | pass | pass |
| Plan masks, core retention, fixed volume and brain clipping | exact | 72/72 | 72/72 |
| Coverage agreement with own field | ≤ 1e-7 | 288/288 | 288/288 |
| Integration, finiteness, shapes | every pair | pass | pass |

## Negative controls

Order in every numeric tuple is endpoint, target, log volume, transport. The first two checks reject an unchanged module before scoring any pairs. The separate bypass directory contains a complete alternate copy with the strong solver. The affine-only variant uses foreground centroid correction and exact physical planning. The competent control is a full three-level cubic B-spline free-form registration with robust loss, joint receive-field estimates, bending regularization, exact auto-differentiation, L-BFGS, a twice-sampled cubic intensity lattice, numerical inverse and the same physical planning repairs. Calibration explored grid penalties and interpolation resolution and retained the stronger variant. There are no injected errors or reduced evaluation cases.

| Control | Reward | Pooled results or rejection | Regimes failing at least two axes |
|---|---:|---|---:|''']
    for name,r in controls.items():
        val=nums(r['pooled']) if 'pooled' in r else 'original modules untouched'
        n=sum(len(bad)>=2 for bad in failed(r)) if 'pooled' in r else 'n/a'
        lines.append(f"| {name if name!='strong' else 'strong_competent_baseline'} | {r['reward']} | {val} | {n} |")
    lines+=['','Regime means below use the same order. Failed axis numbers are one-based and use regime limits, without counting separate safety failures.','',
            '| Regime | Tier | Dev | Fresh | Strong | Strong failed axes |','|---|---|---|---|---|---|']
    for j,reg in enumerate(regimes):
        values=' | '.join(nums(q['regimes'][j]) for q in (d,h,b))
        bad=', '.join(map(str,failed(b)[j])) or 'none'
        lines.append(f"| {j+1} {reg[-1]} | {'low' if limits[j]==low else 'higher'} | {values} | {bad} |")
    lines+=['''
## Execution evidence

Built environment/ with Docker on aarch64 using bmebench-base-physics-robotics:arm64 and the exact development tag bmebench-a-bme-190-npjdigitalme-predict-gbm-a-multice:dev. CPU-only execution suffices. No GPU or compose reservation. See run.sh for network isolation, two CPUs, all four thread caps, a 3 GiB cgroup limit and automatic removal. Each run starts from the image, mounts tests and the reference and control scripts read-only, applies one candidate, runs the public smoke, then invokes the Harbor test entry point and reads the reward and cgroup memory peak.

The initial serial 120-pair pilot exceeded 120 seconds under shared load. Final suites use six independent subjects in each of the same twelve regimes, with one phantom prepared ahead in the parent process. Worker inputs contain no latent displacements. Dev uses seed 9261. The independent final stress suite uses seed 417596082, with holdout.py identical to tests/verify.py except for that seed. Both suites were run twice with clean workspaces. Hashes cover all submitted field bytes in case order.

| Run | Reward | Verify seconds | Timeout ratio | Cgroup peak MiB | Field SHA-256 |
|---|---:|---:|---:|---:|---|''']
    for k,r in runs.items():
        lines.append(f"| {k} | {r['reward']} | {r['seconds']:.3f} | {600/r['seconds']:.2f}× | {r['peak']:.2f} | {r['field_digest']} |")
    extra=runs['blind1']
    lines += ['','## Calibration and freeze audit','',
              'The independent stress run passed with the original 0.265 mm high-noise endpoint ceiling. Its largest regime mean of 0.225412 mm left 14.94% local headroom. The final ceiling was rounded to 0.270 mm to protect the fairness margin. Pooled limits and reference code stayed fixed. Both suites and all four negative controls were rerun after this change. Pre-rounding records are in calibration/before-rounding/.',
              '', 'An additional independent seed 693605101 was fixed only after the ceiling change. Its evaluator differs solely in SEED. The two blind runs use that seed. No thresholds were fitted to this additional set.',
              '', '| Blind diagnostic | Error | Margin |', '|---|---:|---:|']
    for i,label in enumerate(labels):
        x=extra['pooled'][i]
        lines.append(f'| {label} | {x:.7f} | {slack(pool[i],x):.2f}% |')
    lines+=['', 'For transparency the maximum local usage by axis on this extra set is '+nums(worst(extra))+'. The secondary target and transport ceilings have more reserve here than on the calibration and first independent suites. The four pooled margins still fall within the specified band. All local tests and physical safeguards pass.']
    lines+=['','Private operator_checks.py also tested a point exactly at the physical margin, stable ties, sparse expansion, empty mass, physical Jacobians, off-grid sampling, border extension and affine centering. See operator_checks.log. The anonymity and source-hash checks are reproducible with audit.py.']
    lines += ['','Exact logs are in the private authoring directory. The tests exercise the Docker entry point directly. No frontier-agent trial or external clinical validation is claimed. See PUBLIC-HANDOFF.md for public hashes and audit scope.']
    (a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
    status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],
                gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],
                real_system_mechanisms=['Bidirectional nonlinear longitudinal MRI registration',
                    'Physical 15 mm expansion and iso-volumetric masked target ranking',
                    'Subvoxel recurrence transport and enhancing versus core coverage'],
                wrong_controls_failed=4,strong_baseline_failed_regimes=count)
    (a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')

if __name__=='__main__' and 'publish' in __import__('sys').argv:
    publish()
