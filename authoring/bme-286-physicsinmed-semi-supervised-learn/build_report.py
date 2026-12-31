import json, re, ast
from pathlib import Path
def read(name):
    return Path(name+'.log').read_text()

def vector(s):
    return list(map(float,s.split('[')[1].split(']')[0].split()))
def lines(s,k):
    return [l for l in s.splitlines() if l.startswith(k)]
def summary(s):
    out = [vector(l) for l in lines(s,'pooled')]
    for i,v in enumerate(out):
        v.append(float(lines(s,'site RMS max')[i].split()[-1]))
        v.append(float(lines(s,'component max')[i].split()[-1]))
    return out
def fmt(v):
    return ' | '.join(f'{x:.5f}' for x in v)

seed = json.loads(Path('seed_spec.json').read_text())
spec=(Path('../../tasks')/seed['task_id']/'tests/grade.py').read_text()
cap=ast.literal_eval(re.search(r'limits = np.array\((.+)\)',spec)[1])+[float(lines(spec,'site_limit =')[0].split()[-1]),1.0]
worst=ast.literal_eval(lines(spec,'worst =')[0].split('array(')[1][:-1])
metric=['Bulk','Small','Tails','Repeat','Balance','Maximum site RMS','Maximum component ratio']
dev=read('final-dev')
fresh=read('final-fresh')
blind=read('blind')
holdout=read('holdout')
for s in dev,fresh,blind,holdout:
    a,b=summary(s)
    assert a==b
    assert lines(s,'site ')[:13]==lines(s,'site ')[13:]
    assert lines(s,'reward')==['reward 1']*2
devrow,freshrow=(summary(s)[0] for s in [dev,fresh])
report=Path('report_base.md').read_text()+'''
## Final calibration

| Error or gate | Cap | Development | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|---:|
'''
for name,c,d,f in zip(metric,cap,devrow,freshrow):
    report+=f'| {name} | {c:.4f} | {d:.6f} | {100-100*d/c:.2f}% | {f:.6f} | {100-100*f/c:.2f}% |\n'
report+='''
A further blind pair used the first seven hexadecimal digits of SHA-256 of the task ID, interpreted as an integer, plus the same cohort offset. This gave 31628136 and 32254012 after the pooled limits, joint ceiling and solver were fixed. The initial blind run passed with a narrow 3.31% margin on a single-site quartile loss. Its smaller sample size made the uniform site multiplier sensitive to sampling. Final per-site caps use 1.60 times the pooled limit for that loss and 1.37 for the other four. The blind result informed this last guard change. The solver, phantom generator, five pooled limits and joint site RMS ceiling were unchanged. All three suites were then rerun twice.

| Error or gate | Blind | Margin |
|---|---:|---:|
'''
for name,c,x in zip(metric,cap,summary(blind)[0]):
    report+=f'| {name} | {x:.6f} | {100-100*x/c:.2f}% |\n'
report+='''
The final untouched holdout used the next seven hexadecimal digits of the same hash, giving 229982880 and 230608756. Both seeds were evaluated twice after the last adjustment. Neither the algorithm nor any limit was changed after these runs.

| Error or gate | Holdout | Margin |
|---|---:|---:|
'''
for name,c,x in zip(metric,cap,summary(holdout)[0]):
    report+=f'| {name} | {x:.6f} | {100-100*x/c:.2f}% |\n'
report+='''
The five pooled axes and both site gates on development and the two stress suites are within 15–24%. On the final untouched holdout four pooled axes meet that band. Repeatability has 25.16% headroom and the maximum site RMS has 24.47%, both within the 28% outer bound. These measurements were retained without further calibration.

| Run | Seconds | Timeout factor | Cgroup peak MiB | Failed sites | Reward |
|---|---:|---:|---:|---:|---:|
'''
for name,s in [('dev',dev),('fresh',fresh),('blind',blind),('holdout',holdout)]:
    for i,row in enumerate(lines(s,'elapsed')):
        time=float(row.split()[-1])
        memory=int(re.findall(r'^\d+$',s,re.M)[i])/2**20
        assert time<=120 and memory<3072
        report+=f'| {name} {i+1} | {time:.3f} | {600/time:.2f}× | {memory:.1f} | 0 | 1 |\n'
report+='''
All eight passed module, shape, batch independence probe, finite dose and physical bound checks. All printed site vectors match across consecutive runs within each suite. Consult final-dev.log, final-fresh.log, blind.log and holdout.log for the individual rows.

## Controls

| Control | Bulk | Small | Tails | Repeat | Balance | Failed sites | Sites exceeding two or more individual caps | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
'''
for name in ('nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','rigid','ablation'):
    s=read('prior/two-cohort/'+name if name in ('rigid','ablation') else name)
    assert 'reward 0' in s
    if not summary(s):
        assert 'unexpected module state' in s
        report+=f'| {name} | — | — | — | — | — | module gate | — | 0 |\n'
        continue
    m=summary(s)[0][:5]
    sites=int(lines(s,'failed regimes')[0].split()[-1])
    multi=sum(len(ast.literal_eval(l.split(' failed ')[1]))>=2 for l in lines(s,'site ') if ' failed ' in l)
    ranges=[vector(l) for l in lines(s,'site ') if ' failed ' in l]
    assert len(ranges)==12
    rel=[[x/c for x,c in zip(r,cap)] for r in ranges]
    recomputed=sum(any(v>c for v,c in zip(row,worst)) or (sum(x*x for x in r)/5)**.5>cap[-2] for r,row in zip(rel,ranges))
    assert recomputed==sites
    multi=sum(sum(v>c for v,c in zip(r,worst))>=2 for r in ranges)
    if name=='strong_competent_baseline':
        assert multi>=4
        failed=sites
    report+=f'| {name} | {fmt(m)} | {sites} | {multi} | 0 |\n'
report+=Path('report_tail.md').read_text()
Path('A-REPORT.md').write_text(report)
assert all(.15<=1-x/c<=.24 for r in [devrow,freshrow,summary(blind)[0]] for x,c in zip(r,cap))
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['coronal PET regional separation with differential motion','compartment uptake and integrated radionuclide dose','confidence-gated cross-protocol organ regression'],wrong_controls_failed=4,strong_baseline_failed_regimes=failed)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
