from pathlib import Path
from hashlib import sha256
import re,json,tomllib,os,subprocess,ast
from harbor.models.task.task import Task
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
task=Task(t)
assert task.name==a.name
meta=tomllib.loads((t/'task.toml').read_text())
assert meta['environment']['gpus']==0 and 'environment' not in meta['verifier']
seed=json.loads((a/'seed_spec.json').read_text())
files=sorted(p for p in t.rglob('*') if p.is_file())
public=[]
for p in files:
    assert not p.is_symlink() and p.suffix not in {'.gz','.zip','.pyc'}
    s=p.read_text()
    if p.suffix=='.py': ast.parse(s)
    if p.suffix=='.sh':
        assert os.access(p,os.X_OK)
        subprocess.run(['bash','-n',p],check=True)
    assert not re.search(r'Foord|Tilgner|Prjibelski|Wen Hu|Vandelli|Michielsen|Korkin|Narykov|Brian Evans|Justine Hsu|Belchikov|Jarroux|Yi He|Elizabeth Ross|Tomescu|Hajirasouliha|Tartaglia|nature commun|naturecommun|biorxiv|arxiv|github|gitlab|doi:|10\.1038|isoquant|curio|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun',s,re.I),p
    assert seed['title'].lower() not in s.lower() and seed['head_sha'] not in s
    if p.parent.name=='environment' or p.parent==t:
        public.append(sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t)))
for name in ['anchors','pipeline','families','smoke']:
    assert (t/'environment'/(name+'.py')).read_bytes()==(t/'tests'/'fixed_modules'/(name+'.py')).read_bytes()
(a/'PUBLIC-HANDOFF.md').write_text('''# Repair public file freeze

All paths are relative to the task root. The Harbor loader accepted the task. The public surface has one schema smoke, no data archives, no solution or stress fixtures. No paper or repository identifiers, author names, venue, host, account, shared path or mirror references were found. Institutional rights notices and the GPL v2 text remain. The scan covered all '''+str(len(files))+''' task files including tests and solution. SHA-256 of the complete public surface follows.

```
'''+'\n'.join(public)+'\n```\n')
print('checked',len(files),'files, public',len(public))
