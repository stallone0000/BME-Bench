"""Recheck recorded calibration and issue the handoff documents."""
from pathlib import Path
from hashlib import sha256
import re
import json
import tomllib

A = Path(__file__).resolve().parent
s = json.loads((A/'seed_spec.json').read_text())
T = A.parents[1]/'tasks'/s['task_id']
E = T/'environment'
assert tomllib.loads((T/'task.toml').read_text())['environment']['gpus']==0
pattern = r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|\bdoi\b|arxiv|biorxiv|ieee|morphinet|10\.1109|malikteng|\bdeng\b|yiyang|qian|mauger|nasopoulou|williams|niederer|newby|mcculloch|omens|pushprajah|\byoung\b|5a1fb94|2412\.10985|transactions on medical imaging|graph subdivision network'
for p in T.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        assert not re.search(pattern,str(p.relative_to(T))+'\n'+p.read_text(),re.I),p
assert (E/'NOTICE').read_bytes()==b''.join((A/'upstream-repo/LICENSE').read_bytes().splitlines(True)[4:])
files = sorted([T/'instruction.md',T/'task.toml',*[p for p in E.rglob('*') if p.is_file()]])
hand = """# Public handoff

The table covers the complete solver-facing build context and solver-facing task metadata. Paths are relative to the task root. All files are plain UTF-8 or empty. There are no archives, symlinks, private reports, solution files or hidden fixtures in this context. One in-memory smoke input checks interface shape and finite values.

Reviewed the public payload and scanned the entire task tree for article identifiers, author names, upstream links, prohibited accounts, machine and group identifiers, shared paths and mirror strings. Zero matches. The copyright attribution is private and the source disclaimer is intact in NOTICE. The externally assigned directory name is outside the payload.

| File | SHA-256 |
|---|---|
"""
for p in files:
    hand += f'| `{p.relative_to(T)}` | `{sha256(p.read_bytes()).hexdigest()}` |\n'
(A/'PUBLIC-HANDOFF.md').write_text(hand)

from summary import load
import ast
import subprocess

up = A/'upstream-repo'
assert subprocess.check_output(['git','-C',up,'rev-parse','HEAD'],text=True).strip()==s['head_sha']
def records(p):
    return [l for l in p.read_text().splitlines() if l.startswith(('v ','f '))]
assert records(E/'heart.obj')==records(up/'template/template_mesh-myo.obj')
def split(p):
    return ast.dump(next(n for n in ast.walk(ast.parse(p.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='subdivide_faces_fn'))
assert split(E/'model/geometry.py')==split(up/'model/networks.py')
for local,original in [('independent_quartic','quartic'),('independent_cubic','strong-competent-baseline')]:
    for name in ['networks.py','mesh_operations.py']:
        assert (A/'a-controls'/local/name).read_bytes()==(A/'b-controls'/original/name).read_bytes()
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline',
          'independent_quadratic','independent_cubic','independent_quartic']
runs=controls+['oracle1','oracle2']
data={k:load(k) for k in runs}
oracle=data['oracle1']['cases']
assert oracle==data['oracle2']['cases'] and len(oracle)==12
names=list(oracle[0]['metrics'])
rows=[l.split('|')[3:5] for l in (E/'CONTRACT.md').read_text().splitlines() if re.match(r'^\| [A-Z].*\| 0\.',l)]
mean,limit=[dict(zip(names,map(float,col))) for col in zip(*rows)]
assert len(rows)==len(names)==6
for key,d in [('means',mean),('limits',limit)]:
    line=re.search(r'^'+key+r' = np.array\((.*)\)',(T/'tests/verify.py').read_text(),re.M)
    assert ast.literal_eval(line[1])==list(d.values())
def misses(metrics,bounds=limit):
    return [n for n in names if metrics[n]>bounds[n]]
def extrema(cases):
    g=[v for c in cases for v in c['geometry']]
    return [op(v) for op,v in zip((max,min,max),zip(*g))]
registration = (A/'runs/registration.log').read_text().splitlines()
assert registration[0].startswith('Interface OK') and registration[1].startswith('84 frames,')
subprocess.run(['sha256sum','-c',str(A/'regional-freeze.sha256')],cwd=T,check=True)
report=f"""# Cine registration repair

The contract now fixes both targets in the ED heart frame. It specifies equal weighting over all distinct dense slab IDs in each frame before masking. Subtracting a common vector d from every centered shift changes the mean to −d. Thus either sign of the reported 0.8 s mm translation breaks the registration constraint in every scored frame. The coarse call sees only the first acquisition. Its fixed 0.36 mm background translation contributes 0.241 mm RMS or less over the seven frames, below the 0.342 mm pooled ceiling. The contract now quantifies the additional affine bias, plane jitter, sampling, noise, outliers, coverage and motion scales. This addresses the common translation ambiguity without asserting unique recovery from noisy data.

The private Docker regression inspects the actual generator and tests both signs of the witness. It verifies projection equivalence, rejection by the mean constraint and rank two for the observed in-plane normal matrix in each slab and frame. Results were {registration[1]}. The minimum count measures visible vertices per slab. The frozen generator, verifier and oracle hashes all match regional-freeze.sha256. The only public change is CONTRACT.md. The in-house strong control now enforces exact equal-slab centering in its fit.

## Prior regional calibration

The previous independent quartic passed twice and the cubic missed only pooled pumping. Their two source modules are each checked byte for byte against the independent controls. The repair preserves the independent acquisition seeds, 12 regimes, six metrics and physical guards. Two separated ventricular sectors now undergo delayed loss of shortening and reversing shear. The same continuous motion drives both complex volume sampling and signed surface measurements. Reference geometry is checked at both resolutions. Spatially global fits can still track the bulk but blur local gradients, affecting strain, normal error and the position tail.

## Execution

The private audit matches the OBJ records and subdivision function AST to the pinned checkout. The driver constructs 1,558 and 6,238 point meshes from 388 labeled vertices using oriented subdivision and normalized neighbor updates. The first hook resolves wrapped motion. The driver lifts it along 4,680 edges before the second hook estimates dense corrections from incomplete normal projections. The revised reference uses more localized radial basis functions with weaker coarse shrinkage, temporal regularization and robust joint slab registration. It uses only observations, without case identifiers or trained weights. These synthetic kinematic scores do not establish clinical performance.

Both edited hooks and four protected file hashes are required. The verifier holds truth in the parent and stages only the permitted files. The worker shares the container and is not a security sandbox. A standalone program leaves both hooks unchanged. The decoupled control uses motion alone. The in-house strong baseline combines quartic motion, cubic residuals, robust strip alignment and safety projection. The independent cubic and quartic controls both use circular extrapolation, joint regularized correction and temporal smoothing.

## Offline ARM64 Docker results

Run ./gate.sh then python3 audit.py from the authoring directory. Image {(A/'runs/image').read_text().strip()} uses two CPUs and no GPU. Each run uses a fresh auto-removed container with 3 GiB memory and swap-total limits. Times include grading. Peaks use cgroup memory.peak. Raw logs are under runs/. Previous Harbor jobs and the independent freeze predate this repair.

| Run | Regimes passed / 12 | Multi-axis misses | Reward | Seconds | Peak MiB | Pooled misses |
|---|---:|---:|---:|---:|---:|---|
"""
elapsed=[]
multi={}
for k,obj in data.items():
    info={a:float(b) for a,b in (l.split() for l in (A/'runs'/f'{k}.log').read_text().splitlines()[-3:])}
    sec=info['elapsed_ms']/1000
    peak=info['memory_peak_bytes']/2**20
    passed=obj['counts']['pass']
    assert peak<=3072 and info['reward']==int(all(obj['families'].values()))==int(k.startswith('oracle'))
    assert obj['families']['execution'] and obj['families']['submission']==(k not in controls[:2])
    assert len(obj['cases'])==12
    if k.startswith('oracle'):
        elapsed.append(sec)
    for c in obj['cases']:
        assert c['pass']==(c['safe'] and not misses(c['metrics']))
    multi[k]=sum(len(misses(c['metrics']))>=2 for c in obj['cases'])
    pooled=misses(obj['means'],mean)
    assert obj['families']['pooled']==(not pooled)
    if k in controls[3:]:
        assert multi[k]>=4 and len(pooled)>=2 and all(c['safe'] for c in obj['cases'])
    report+=f"| {k} | {passed} | {multi[k]} | {info['reward']} | {sec:.3f} | {peak:.2f} | {', '.join(pooled) or 'None'} |\n"
assert max(elapsed)<120
report+=f"""
Oracle scores, geometry and decisions matched exactly. Timeout headroom is {600/max(elapsed):.1f}×. Both runs passed all individual and pooled checks. Discrete gates require exact shapes, finite floating arrays, both edits and every protected hash. They have no fractional margin.

## Calibration

Headroom is 100 × (ceiling − error) / ceiling. Worst is the largest regime value for that metric.

| Metric | Scope | Oracle | Independent quartic | Independent cubic | Ceiling | Headroom |
|---|---|---:|---:|---:|---:|---:|
"""
for n in names:
    for scope,bound in [('mean',mean),('worst',limit)]:
        def value(k):
            return data[k]['means'][n] if scope=='mean' else max(r['metrics'][n] for r in data[k]['cases'])
        v,a,b=map(value,['oracle1','independent_quartic','independent_cubic'])
        margin=100*(1-v/bound[n])
        assert 15<=margin<=24
        report+=f'| {n} | {scope} | {v:.9f} | {a:.9f} | {b:.9f} | {bound[n]} | {margin:.2f}% |\n'
report+="""
Physical invariants are absolute guards across all vertices, faces, times and scales. For the lower bound the margin uses (value − floor) / floor.

| Oracle guard | Extreme | Requirement | Margin |
|---|---:|---:|---:|
"""
for label,v,b in zip(['Motion mm','Projected orientation','Area ratio'],extrema(oracle),[23.5,.30,1.35]):
    report+=f"| {label} | {v:.8f} | {'≥' if b==.30 else '≤'} {b} | {100*abs(v-b)/b:.2f}% |\n"
report+="""
## Individual ceiling violations

| Regime | Independent quartic | Independent cubic | In-house strong |
|---|---|---|---|
"""
for i,c in enumerate(oracle):
    row=[c['name']]
    for k in ['independent_quartic','independent_cubic','strong_competent_baseline']:
        row.append(', '.join(misses(data[k]['cases'][i]['metrics'])) or 'Pass')
    report+='| '+' | '.join(row)+' |\n'
(A/'A-REPORT.md').write_text(report)
strong='strong_competent_baseline'
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],
            gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],
            real_system_mechanisms=['labeled biventricular subdivision and motion lift','wrapped anisotropic cine motion','regional shortening and circumferential shear','dense signed constraints and framewise zero-mean slab registration','strain, jerk and ventricular envelope assessment'],
            wrong_controls_failed=len(controls),strong_baseline_failed_regimes=data[strong]['counts']['fail'],
            strong_baseline_multi_axis_failed_regimes=multi[strong],
            independent_quartic_failed_regimes=data['independent_quartic']['counts']['fail'],
            independent_quartic_multi_axis_failed_regimes=multi['independent_quartic'])
(A/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
