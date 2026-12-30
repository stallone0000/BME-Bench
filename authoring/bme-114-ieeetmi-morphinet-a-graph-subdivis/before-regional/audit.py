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
for p in (A/'a-controls/independent_quadratic').glob('*.py'):
    assert p.read_bytes()==(A/'b-controls/strong-competent-baseline'/p.name).read_bytes()

controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','independent_quadratic']
runs=controls+['oracle1','oracle2']
data={k:load(k) for k in runs}
oracle=data['oracle1']['cases']
assert oracle==data['oracle2']['cases'] and len(oracle)==13
names=list(oracle[-1]['metrics'])
rows=[l.split('|')[3:5] for l in (E/'CONTRACT.md').read_text().splitlines() if re.match(r'^\| [A-Z].*\| 0\.',l)]
mean,limit=[dict(zip(names,map(float,col))) for col in zip(*rows)]
assert len(rows)==len(names)==6
for key,d in [('mean',mean),('limit',limit)]:
    line=re.search(r'^'+key+r'=np.array\((.*)\)',(T/'tests/verify.py').read_text(),re.M)
    assert ast.literal_eval(line[1])==list(d.values())
def misses(c):
    bound=mean if c['name']=='pooled' else limit
    return [n for n in names if c['metrics'][n]>bound[n]]
def extrema(cases):
    g=[v for c in cases[:-1] for v in c['geometry']]
    return [op(v) for op,v in zip((max,min,max),zip(*g))]
report=f"""# Role A repair and verification

The previous independent quadratic fit passed 13/13. The old ceilings left 67–84% headroom. We retained the independent twelve acquisitions, seeds and grading definitions. The motion field now includes stronger, more localized delayed loss of shortening and a spatially separated patch of circumferential shear with different timing. Both fields act on the anisotropic complex grid and the dense signed observations before corruption. The grader checks the true geometry at both scales before inference. There is no added solver input or hidden scoring term. All twelve thresholds changed together. The reference solver is unchanged.

## Execution path

The OBJ vertex, color and face records and the subdivision face operator AST match the pinned checkout. Each driver call constructs both labeled meshes from 388 sites via oriented splits and degree-normalized neighbor messages. The first hook estimates motion for 1,558 sites. The driver lifts those displacements along 4,680 edges. The second hook receives that result and noisy slab measurements for 6,238 sites. The oracle fits wrapped complex motion with robust spatial basis regression and temporal prediction, then jointly estimates dense residual motion and slab translations. Its temporal regularization trades tracking fidelity against jerk. The learned segmentation and training stages are outside this inference task. These are phantom metrics, not patient outcomes.

The verifier stages four hash-checked files and two changed hooks. It runs the driver as an unprivileged child and scores binary outputs against parent-held truth. Interface checks and file hashes do not establish complete protection against malicious code. The standalone decoder and untouched starter both fail the required module boundary. The decoupled control only reconstructs from encoded motion. The quartic control uses robust branch selection, temporal regularization, safety projection and joint cubic correction with slab estimation. The independent quadratic control is byte-identical to the two modules that passed Role B.

## Docker evidence

Run `./gate.sh && python3 audit.py` here. The ARM64 image was built offline from the authorized base. Image ID is `{(A/'runs/image').read_text().strip()}`. Each run used a fresh auto-removed container with no network, two CPUs, a 3 GiB memory and swap-total limit and no GPU. Results use cgroup memory.peak and elapsed verifier time. Raw JSON and resource observations are in runs/*.log. Earlier Harbor results predate this repair.

| Run | Pass / 13 | Fail | Reward | Seconds | Peak MiB | Pooled misses or rejection |
|---|---:|---:|---:|---:|---:|---|
"""
elapsed=[]
for k in runs:
    obj=data[k]
    info={a:float(b) for a,b in (l.split() for l in (A/'runs'/f'{k}.log').read_text().splitlines()[-3:])}
    sec=info['elapsed_ms']/1000
    peak=info['memory_peak_bytes']/2**20
    passed=obj['counts']['pass']
    assert peak<=3072 and info['reward']==int(passed==13)==int(k.startswith('oracle'))
    if k.startswith('oracle'):
        elapsed.append(sec)
    if k in controls[:2]:
        assert 'submission boundary' in obj['error']
        note='Unchanged hooks'
    else:
        cases=obj['cases']
        assert 'error' not in obj and len(cases)==13
        d,p,r=extrema(cases)
        assert d<=23.5 and p>=.30 and r<=1.35
        assert all(c['pass']==(not misses(c)) for c in cases)
        note=', '.join(misses(cases[-1])) or 'None'
    report+=f"| {k} | {passed} | {13-passed} | {info['reward']} | {sec:.3f} | {peak:.2f} | {note} |\n"
assert max(elapsed)<120
report+=f"""
Oracle case metrics, bounds and decisions were identical. The 600 s verifier allowance is {600/max(elapsed):.1f} times the slower run.

## Calibration

Headroom is 100 × (ceiling − error) / ceiling. Worst means the largest individual regime value for that column.

| Metric | Scope | Oracle | Quartic | Quadratic | Ceiling | Headroom |
|---|---|---:|---:|---:|---:|---:|
"""
for n in names:
    for scope,bound in [('mean',mean),('worst',limit)]:
        def value(k):
            c=data[k]['cases']
            return c[-1]['metrics'][n] if scope=='mean' else max(r['metrics'][n] for r in c[:-1])
        v,a,b=map(value,['oracle1',*controls[-2:]])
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
Both oracle runs passed 12/12 individual regimes and 1/1 pooled check. The discrete gates require exact compliance with both hook signatures, both edited modules, all four fixed files, shapes, finite floating values and all geometry checks. No fractional slack applies.

## Individual ceiling violations

| Regime | Quartic | Independent quadratic |
|---|---|---|
"""
for a,b in zip(*(data[k]['cases'][:-1] for k in controls[-2:])):
    report+=f"| {a['name']} | {', '.join(misses(a)) or 'Pass'} | {', '.join(misses(b)) or 'Pass'} |\n"
counts=[]
for k in controls[-2:]:
    cases=data[k]['cases'][:-1]
    failed=sum(not c['pass'] for c in cases)
    multi=sum(len(misses(c))>=2 for c in cases)
    assert multi>=4
    counts.append((failed,multi))
    report+=f'\n{k} failed {failed}/12 regimes, including {multi} with at least two simultaneous misses.\n'
(A/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],
            gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],
            real_system_mechanisms=['labeled biventricular subdivision and motion lift','wrapped anisotropic cine motion','regional shortening and circumferential shear','dense signed constraints and slab registration','strain, jerk and ventricular envelope assessment'],
            wrong_controls_failed=len(controls),strong_baseline_failed_regimes=counts[0][0],
            strong_baseline_multi_axis_failed_regimes=counts[0][1],independent_quadratic_failed_regimes=counts[1][0])
(A/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
