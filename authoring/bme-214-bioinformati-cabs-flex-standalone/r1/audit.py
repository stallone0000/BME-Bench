import hashlib, pathlib, re, sys, json, tomllib
a=pathlib.Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
files=sorted(p for p in t.rglob('*') if p.is_file())
public=[p for p in files if p.parent==t or 'environment' in p.parts]
pattern=r'(?i)bioinformatics|nithin|wr[oó]blewski|szuka[lł]o|fasemire|kuriata|kurcinski|koli[nń]ski|kmiecik|arxiv|biorxiv|doi\b|github|gitlab|cabs|lcbio|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|https?://|10\.1093|2606\.24487'
for p in files:
    assert not p.is_symlink()
    assert not re.search(pattern,str(p.relative_to(t))+'\n'+p.read_text()),p
    if p.suffix=='.py':compile(p.read_text(),p.name,'exec')
import ast
tree=ast.parse((t/'tests/verify_suite.py').read_text())
params={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('IMMUTABLE_SHA256','PREFIX_SPECS','LIMITS_WORST','LIMITS_POOLED')}
for name,digest in params['IMMUTABLE_SHA256'].items():
    assert hashlib.sha256((t/'environment'/name).read_bytes()).hexdigest()==digest
for name,(n,digest) in params['PREFIX_SPECS'].items():
    src=(t/'environment'/name).read_bytes()
    assert hashlib.sha256(src[:n]).hexdigest()==digest and src[:n].endswith(b'# EDIT BELOW\n')
    inc='reduce' if name=='cluster.py' else 'profiles'
    compile(src[:n]+(t/'solution'/f'{inc}.inc').read_bytes(),name,'exec')
contract=(t/'environment/CONTRACT.md').read_text()
for key,x in params['LIMITS_POOLED'].items():
    y=params['LIMITS_WORST'][key]
    assert f'| {key.title()} | {x:.4f} | {y:.4f} |' in contract
from harbor.models.task.config import TaskConfig
cfg=TaskConfig.model_validate(tomllib.loads((t/'task.toml').read_text()))
assert cfg.environment.gpus==0 and cfg.verifier.timeout_sec==600
assert len(public)==10 and len(files)==21
for i,(stem,chain) in enumerate([('1A2K','A'),('1D4T','A'),('1JBU','L'),('3BCI_ds','A'),('5C2N_1','B')]):
    rows=(a/'upstream-repo/tests/inputs'/f'{stem}.pdb').read_text().splitlines()
    xyz=[list(map(float,row[30:54].split())) for row in rows if row.startswith('ATOM') and row[12:16].strip()=='CA' and row[21]==chain]
    assert xyz==[list(map(float,row.split())) for row in (t/f'tests/trace{i}.xyz').read_text().splitlines()]
    print(stem,chain,len(xyz),'verified')
with open(a/'PUBLIC-HANDOFF.md','w') as out:
    print('''# Round 1 public handoff

The public surface is instruction.md, task.toml and the eight files under environment/. Build from environment/ alone. The image includes one interface smoke case. Run it with `python3 smoke.py` after implementing both methods.

The contract defines the serial separation, replica inventory, returned profiles, all tolerances and the pooled and regime limits. The two edit markers delimit the submission. The five staged module names are in the contract.

The anonymity scan covered task filenames and text. The fixed files and prefixes match the integrity declarations. The CPU configuration parsed successfully. Paths below are relative to the task root.

## SHA-256

```text''', file=out)
    for p in public: print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(t),sep='  ',file=out)
    print('```',file=out)
print('Audit passed',len(files),'files',len(public),'public')
