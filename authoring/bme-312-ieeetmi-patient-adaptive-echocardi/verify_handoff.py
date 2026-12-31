from pathlib import Path
import json,hashlib,re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
expected=json.loads((a/'limits.json').read_text())
rows=re.findall(r'^\| [^|]+ \| (0\.\d+) \| (0\.\d+) \|$',(t/'environment/CONTRACT.md').read_text(),flags=re.M)
assert [list(map(float,col)) for col in zip(*rows)]==expected
receipts={}
for name in ['dev','fresh']:
    def receipt(i):
        lines=(a/f'results/{name}{i}.log').read_text().splitlines()
        assert int(lines[-1])<=3*2**30
        assert float(lines[-3].split()[1])<120
        return json.loads(lines[-2])
    d=receipt(1)
    assert receipt(2)==d and d['reward']==1
    for lim,row in zip(expected,[d['pooled'],list(map(max,zip(*d['regimes'])))]):
        margins=[round(100*(1-v/l),4) for v,l in zip(row,lim)]
        print(name,margins)
        assert all(15<=m<=24 for m in margins)
    receipts[name]=d
assert receipts['dev']['key']!=receipts['fresh']['key']
assert receipts['dev']['trace']!=receipts['fresh']['trace']
assert (t/'solution/solve.sh').stat().st_mode & 0o111
for file in (a/'a-controls').iterdir():
    res=json.loads((a/f'results/{file.name}.log').read_text().splitlines()[-2])
    assert res['reward']==0
    if file.name=='strong_competent_baseline':
        regimes=sum(n>=2 for n in res['regime_failures'])
        assert regimes>=4 and len(res['failed'])>=2
assert (a/'A-REPORT.md').is_file()
seed=json.loads((a/'seed_spec.json').read_text())
result=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],
    gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
    real_system_mechanisms=['Causal masked polar B-mode reconstruction','Motion and gain inference from sparse focused lines','Particle entropy feedback and budgeted next-frame transmit scheduling','Measured-pixel projection and interval calibration'],
    wrong_controls_failed=4,strong_baseline_failed_regimes=regimes)
(a/'A-STATUS.json').write_text(json.dumps(result,indent=2)+'\n')
