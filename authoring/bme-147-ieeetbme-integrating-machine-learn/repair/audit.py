from pathlib import Path
import re,zipfile,hashlib,ast,json,subprocess
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
assert subprocess.check_output(['git','-C',str(a/'upstream-repo'),'rev-parse','HEAD'],text=True).strip()==seed['head_sha']
banned=rb'(?i)integrating machine learning|IEEE|TBME|Emily Y|Miller|Tian Tan|Uhlrich|Falisse|doi\.org|10\.1109|10\.64898|2025\.12\.19\.695562|biorxiv|arxiv|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|opencap|utahmobl'
public={}
for f in sorted(t.rglob('*')):
 assert f.name!='__pycache__' and f.suffix not in ('.pyc','.pyo','.gz','.zip')
 if not f.is_file(): continue
 data=f.read_bytes()
 assert not re.search(banned,data),f
 if zipfile.is_zipfile(f):
  with zipfile.ZipFile(f) as z:
   for name in z.namelist():
    assert not re.search(banned,name.encode()+z.read(name)),(f,name)
 if f.suffix=='.py':ast.parse(data)
 path=str(f.relative_to(t))
 if path.startswith('environment/') or path in ['instruction.md','task.toml']:
  public[path]=hashlib.sha256(data).hexdigest()
image='bmebench-a-'+a.name+':dev'
rows=subprocess.check_output(['docker','run','--rm','--cpus=2','--memory=3g','--network=none',image,'bash','-ec','find . -type f -exec sha256sum {} +'],text=True)
workspace={k[2:]:v for v,k in [row.split('  ',1) for row in rows.splitlines()]}
assert workspace=={p[12:]:v for p,v in public.items() if p.startswith("environment/")},set(workspace)
spec=(t/'environment/CONTRACT.md').read_text()
def read_assignment(f, key):
 return next(ast.literal_eval(n.value) for n in ast.parse(f.read_text()).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)==key)
ver=t/'tests/evaluate_hidden.py'
dev=read_assignment(a/'dev-eval/evaluate_suite.py','DEFAULT_THRESHOLDS')
for typ,k,col in [('POOLED_CEILINGS','pooled',2),('WORST_CASE_CEILINGS','worst_regime',3)]:
 d=read_assignment(ver,typ)
 assert d==dev[k]
 for name,val in d.items():
  line=next(l for l in spec.split('### 6.2')[1].splitlines() if '`'+name+'`' in l)
  assert float(line.split(' | ')[col].split('$')[1].split()[-1])==val
for path,v in read_assignment(ver,'IMMUTABLE_SHA256').items():
 assert workspace[path]==v
print(len(public),'public files',len(workspace),'image files, all matched. No anonymity findings.')
for f in (t/'tests/fixtures').glob('*/trial/trial_meta.json'):
 d=json.loads(f.read_text())
 if d['gait_style']=='treadmill':assert len(d['treadmill_belt_velocity_xz'])==2
(a/'PUBLIC-HANDOFF.md').write_text(f'''# Blind handoff for hybrid gait dynamics

The CPU-only workspace uses `bmebench-base-physics-robotics:arm64` with two CPUs, 4096 MB RAM, 8192 MB storage, a 900 s verifier and a 3600 s agent budget. The RSS limit is 3 GiB. The Docker build uses the default root user. The only public input is the single overground smoke trial.

Read `instruction.md` and `environment/CONTRACT.md` for the API, physical conventions, immutable files, required calls and grading rules. The treadmill correction vector is required on treadmill trials. Section 6.2 gives the eleven pooled and nine individual ceilings. All physical checks and both sets of ceilings must pass.

## Anonymity and integrity

No paper or repository identifiers, author names, private paths, personal account or host identifiers, mirror addresses or Python cache files were found in the task tree. The check covered text, binary data and archive members. All {len(workspace)} files in the built workspace matched their source digests. The following {len(public)} SHA-256 entries cover every public file, including dotfiles, relative to the task root.

```text
'''+''.join(f'{v}  {k}\n' for k,v in public.items())+'```\n')
