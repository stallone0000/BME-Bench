"""Reproducible public bundle checks and content manifest."""
from pathlib import Path
import hashlib, re, tomllib, json, ast, subprocess
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
s=json.loads((a/'seed_spec.json').read_text())
files=sorted(p for p in t.rglob('*') if p.is_file())
pattern='|'.join([re.escape(s['title']),re.escape(s['doi']),re.escape(s['venue']),re.escape(s['head_sha']),r'arxiv|biorxiv|10\.1038|github|gitlab|predict[-_ ]?gbm|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|zimmer|weidner|balcerak|kofler|krupa|ezhov|cepeda|zhang|lowengrub|menze|wiestler|2509\.13360'])
public=[]
for p in files:
    assert not p.is_symlink()
    match=re.search(pattern,p.read_text(),re.I)
    assert not match,(p,match)
    if p.suffix=='.py':
        ast.parse(p.read_text())
    if p.suffix=='.sh':
        subprocess.run(['bash','-n',str(p)],check=True)
        assert p.stat().st_mode & 0o111
    if p.is_relative_to(t/'environment') or p.parent==t:
        public.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t)))
m=tomllib.loads((t/'task.toml').read_text())
assert m['environment']['gpus']==0 and 'environment' not in m['verifier']
assert (t/'environment/LICENCE').read_bytes()==(a/'upstream-repo/LICENCE').read_bytes()
reg=(t/'tests/b_grader.py').read_text()
assert (a/'r2/fresh.py').read_text()==reg.replace('MASTER_SEED = 684127','MASTER_SEED = 965129371')
assert 'MASTER_SEED = 684127' in reg
assert (a/'r2/confirm.py').read_text()==reg.replace('MASTER_SEED = 684127','MASTER_SEED = 1545331978')
assert (a/"r2/testset.py").read_text()==reg.replace("MASTER_SEED = 684127","MASTER_SEED = 2971137266")
subprocess.run(["sha256sum","-c",str(a/"r2/testset.sha256")],cwd=a.parents[1],check=True)
subprocess.run(['sha256sum','-c',str(a/'r2/confirm.sha256')],cwd=a.parents[1],check=True)
assert [l for l in (a/'r2/before_prior/frozen.sha256').read_text().splitlines() if 'solution/refine.py' not in l]==[l for l in (a/'r2/frozen.sha256').read_text().splitlines() if 'solution/refine.py' not in l]
for i,base in enumerate((20495183,472021611,593725217),2):
    assert (a/f'r2/panel{i}.py').read_text()==reg.replace('MASTER_SEED = 684127',f'MASTER_SEED = {base}')
subprocess.run(['sha256sum','-c',str(a/'r2/holdouts.sha256')],cwd=a.parents[1],check=True)
assert (a/'r2/frozen.sha256').read_bytes()==(a/'r2/holdouts_frozen.sha256').read_bytes()
seeds=[190_000_000+100000*i+j*97+k*7919+base*1000003
       for base in (684127,556419,420785913,197231767,812953643,965129371,20495183,472021611,593725217,1545331978,2971137266)
       for i in range(4) for j in range(40) for k in range(30)]
assert len(set(seeds))==len(seeds)
for x in ast.parse(reg).body:
    if isinstance(x,ast.Assign) and x.targets[0].id.endswith('HASHES'):
        for p,sha in ast.literal_eval(x.value).items():
            assert hashlib.sha256((t/'environment'/p).read_bytes()).hexdigest()==sha
config={x.targets[0].id:ast.literal_eval(x.value) for x in ast.parse((t/'tests/b_metrics.py').read_text()).body if isinstance(x,ast.Assign)}
contract=(t/'environment/CONTRACT.md').read_text()
for scope,vals in config['CEILINGS'].items():
    assert '| '+scope+' | '+' | '.join(map(str,vals.values()))+' |' in contract
for k,x in config.items():
    if k.startswith("SAFEGUARD"): assert str(x) in contract
for p in t.rglob('*'):
    assert not p.is_symlink()
    assert p.is_dir() or p.suffix in ('.py','.sh','.md','.toml','.cpp') or p.name in ('Dockerfile','LICENCE')
subprocess.run(['sha256sum','-c',str(a/'r2/frozen.sha256')],cwd=t,check=True)
subprocess.run(['sha256sum','-c',str(a/'r2/winner.sha256')],cwd=a.parents[1],check=True)
print(len(files),'checked,',len(public),'public hashes')
print('pass: anonymous content, license, syntax, verifier hashes, thresholds and disjoint development, calibration and validation seed ranges')
(a/'PUBLIC-HANDOFF.md').write_text('''# Round 2 public handoff

The public task is a CPU-only longitudinal MRI and target coverage audit. The fixed pipeline commits two equal-volume masks before follow-up registration. The contract specifies the rotation pivot, acquisition order, signal response, displacement conventions, scoring masks, all 25 accuracy ceilings and per-pair safeguards. The public smoke test checks one small interface example.

The content and path audit covers the full task tree. It found no source identifiers, personal accounts, host paths, mirror addresses, archives or links. The Apache license is retained intact. The SHA-256 manifest below covers every solver-visible file, relative to the task root.

```text
'''+ '\n'.join(public)+'\n```\n')
