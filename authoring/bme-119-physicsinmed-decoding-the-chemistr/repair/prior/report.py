from pathlib import Path
import ast, hashlib, json, math, re, tomllib

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
grade=(t/'tests/check.py').read_text()
axes='Pulse Peroxide Oxygen Acidity Turnover Rate'.split()
pool,worst=[ast.literal_eval(re.search(key+r'=np.array\((.*)\)',grade)[1]) for key in ('pooled','limits')]
contract=(t/'environment/CONTRACT.md').read_text()
for m,x,y in zip(axes,pool,worst):
    row=next(line for line in contract.splitlines() if line.startswith('| '+m+' |'))
    assert list(map(float,row.split('|')[-3:-1]))==[x,y]
work=(t/'tests/workload.py').read_bytes()
assert hashlib.sha256(work).hexdigest() in (a/'b-controls/frozen.sha256').read_text()
grid=ast.literal_eval(next(x.value for x in ast.parse(work).body if isinstance(x,ast.Assign) and x.targets[0].id=='design'))
names=['oracle1','oracle2','nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','independent_strong']
def read(name):
    lines=(a/(name+'.log')).read_text().splitlines()
    rows=[json.loads(x) for x in lines if x.startswith('{')]
    assert len(rows)==len(grid)==12
    log=dict(x.split('=',1) for x in lines[-3:])
    assert int(log['peak_bytes'])<=3*1024**3
    assert float(log['reward'])==int(name.startswith('oracle'))
    if name in names[2:4]:
        assert all('driver exit' in r['error'] for r in rows)
        return rows,log,[],[]
    for r in rows:
        assert r['failed']==[m for m,l in zip(axes,worst) if r['scores'][m]>l]
    scores=[[r['scores'][m] for r in rows] for m in axes]
    return rows,log,[math.sqrt(sum(v*v for v in col)/12) for col in scores],list(map(max,scores))
data={name:read(name) for name in names}
ref,_,p,w=data['oracle1']
for x,y in zip(ref,data['oracle2'][0]):
    assert x['pass'] and y['pass'] and x['scores']==y['scores'] and x['consistency']==y['consistency']
slow=max(int(data[n][1]['elapsed_ms']) for n in names[:2])/1000
assert slow<=120
validation=(a/'validation.log').read_text().splitlines()[-1]
assert validation.startswith('largest')
doc=f"""# Role A repair verification

The frozen Role B generator and the reference implementation were retained. The original limits left 70–87% headroom and admitted the independent control. The new pooled and individual error budgets use roughly 1.23 times the corresponding reference errors. The public contract now quantifies detector noise and missingness. No seeds, records, physical parameters or consistency tolerances changed. Temporary NPZ files use a writable temporary directory so /tests can stay read-only.

## System and evidence

Twelve measured and target cell pairs receive the same 30 Gy train within each pair. Mixing, persistence, missing gates, correlated bursts and drift obscure the dose modulation. The inferred sequence drives oxygen depletion, dynamic acidity and peroxide kinetics in a different initial oxygen environment. Gross consumption and recombination distinguish compensating reaction flows even when net concentrations agree. This is pure-water simulation without a clinical outcome claim.

The hash-checked bench.py calls UnitCell.reconstruct, the preserved chunk builder, the dose-rate and LET source, advance and the mass-action kernel for boundary speeds. The verifier checks the chunk syntax trees and five immutable files. A separate executable alone leaves both required calls unimplemented. PROVENANCE.md maps the retained upstream functions. The oracle derives a quadratic operator from the actual rate and derivative routines, propagates pulse sensitivities, jointly fits swept modulation and detector errors, then integrates 15 species and three pathway increments. The grader independently propagates each estimate and the truth with the 73-channel kernel. It uses LSODA through 50 ms and Radau for longer spans.

The upstream fixture comparison in golden.log covers six single-pulse cases. Final oxygen and peroxide deviations were below 2.7e-6 µM and minimum pH deviations below 3.3e-7. validate.py checked time, dose, charge and all 12 target truths in Docker. Against all-Radau replay, maximum absolute differences for state, increment and transformed speed were {validation[8:]}.

## Accuracy

Each cell shows pooled / worst record RMS. Headroom is 100 × (limit − error) / limit.

| Axis | Oracle | Limits | Headroom | Static | A strong | B strong |
|---|---:|---:|---:|---:|---:|---:|
"""
for i,m in enumerate(axes):
    margin=[1-p[i]/pool[i],1-w[i]/worst[i]]
    assert all(.15<=x<=.24 for x in margin)
    def pair(x,y):
        return f'{x[i]:.10g} / {y[i]:.10g}'
    doc+=f'| {m} | {pair(p,w)} | {pair(pool,worst)} | {margin[0]:.2%} / {margin[1]:.2%} | '+' | '.join(pair(*data[n][2:]) for n in names[4:])+' |\n'
doc+="""
Both runs passed integrity, interface, finite shape, positivity, dose corridor and total dose checks in 12/12 records. Numerical consistency is a separate hard requirement.

| Maximum discrepancy | Oracle | Tolerance | Headroom |
|---|---:|---:|---:|
"""
for j,(label,lim) in enumerate(zip(['State (µM)','Increment (µM)','Transformed speed'],[2e-6,2e-6,2e-4])):
    err=max(r['consistency'][j] for r in ref)
    doc+=f'| {label} | {err:.10g} | {lim} | {1-err/lim:.4%} |\n'
doc+=f"""
## Docker verification

Built bmebench-a-{a.name}:dev on ARM64 with the authorized CPU base. run-docker.sh uses fresh auto-removed offline containers with two CPUs, 3 GiB memory and no extra swap. The two consecutive oracle runs had identical record scores and consistency errors. Timeout margin was {600/slow:.2f}×. Times include verifier physics. Peaks use cgroup memory.peak.

| Run | Reward | Pooled axes failed | Records failed | Records failing ≥2 axes | Families failed | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
counts=[]
for n,(rows,log,x,y) in data.items():
    pooled=sum(v>lim for v,lim in zip(x,pool))
    multiple=[r for r in rows if len(r.get('failed',[]))>=2]
    if n in names[-2:]:
        assert pooled>=2 and len({r['family'] for r in multiple})>=4
        counts.append(len(multiple))
    bad=[r for r in rows if not r['pass']]
    doc+=f"| {n} | {log['reward']} | {pooled if x else 'unscored'} | {len(bad)} | {len(multiple) if x else 'unscored'} | {len({r['family'] for r in bad})} | {int(log['elapsed_ms'])/1000:.3f} | {log['peak_bytes']} |\n"
count=min(counts)
doc+="""
The untouched starter and the independent predict.py both leave the required driver calls unresolved. When explicitly invoked outside grading, the standalone implementation clears all accuracy and consistency bounds on these same records (check_bypass.py and independent.log). Static applies the nominal train with full chemistry. A strong fits drift, detector lag, individual dose deviations and a continuously refined carrier with quadrature slopes. B strong is the unmodified independent six-iteration robust Gauss–Newton control, copied into a-controls/independent_strong. Both complete physical replay. The status records the smaller count of records failing at least two axes across the two controls. Individual logs include per-record scores.

| ID | Family | O₂ measured → target (µM) | pH | LET | A strong failures | B strong failures |
|---|---|---:|---:|---:|---|---|
"""
for k,(family,o,target,ph,let,*_) in enumerate(grid):
    doc+=f"| {k} | {family} | {o} → {target} | {ph} | {let} | "+' | '.join(', '.join(data[n][0][k]['failed']) or 'none' for n in names[-2:])+' |\n'
(a/'A-REPORT.md').write_text(doc)
files=sorted(p for p in t.rglob('*') if p.is_file())
for p in files:
    assert not p.is_symlink()
    pattern=r'tonneau|labarbe|lucas|heuskin|radiopyo|boscolo|blain|phys[.] med|physics in medicine|chemistry of the flash|github|gitlab|doi[:./]|arxiv|biorxiv|@unamur|/data/shared|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|tuna|tsinghua|aliyun|hf-mirror|1361-6560|ae1fcc|454e6200'
    assert not re.search(pattern,p.read_text(),re.I),p
    if p.suffix=='.py':ast.parse(p.read_text())
    if p.suffix=='.toml':tomllib.loads(p.read_text())
public=[p for p in files if p.parent in (t,t/'environment')]
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

The following SHA-256 hashes use paths relative to the task root. All public files were inspected for paper, repository, author, venue, DOI, personal account, machine, group, mirror and host path identifiers. No provenance or anonymity leaks were found. The only external links are part of the standard license texts. The build context contains one synthetic interface smoke and no hidden fixtures, archives, solutions or verifier code.

```text
'''+''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t))+'\n' for p in public)+'```\n')
print(len(public),'public files;',len(files),'total')
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['dose-rate and LET dependent radiolytic production','stiff 73-channel water kinetics with dynamic pH and finite oxygen','gated chemical readout inversion under drift and dropout','paired oxygen replay with integrated reaction turnover'],wrong_controls_failed=5,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
