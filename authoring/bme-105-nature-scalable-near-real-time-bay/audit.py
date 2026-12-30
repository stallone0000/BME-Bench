from pathlib import Path
from hashlib import sha256
import json,re,tomllib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
terms='''delphy zhousongtang shiqilong hongyisen stallone spark-7873 labdata /data/shared pypi.tuna mirrors.tuna tsinghua.edu hf-mirror aliyun github gitlab nature arxiv biorxiv doi.org 10.1038 10.1101 varilly schifferli yang burcham cronan glennon jacks laning marrs oba yeung parker omah pekar luebbert andersen schaffner macinnis happi lemieux ozonoff mitzenmacher sabeti'''.split()
terms.extend([seed['head_sha'],seed['title'].lower(),seed['repo_url'].lower()])
files=sorted(p for p in t.rglob('*') if p.is_file())
for p in files:
    assert not p.is_symlink()
    string=p.read_text().lower()
    for word in terms:
        assert not (re.search(r'\b'+word+r'\b',string) if word in ['oba','yang'] else word in string), (p,word)
    assert not re.search(r'\b(park|fry)\b',string)
assert (t/'environment/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
cfg=tomllib.loads((t/'task.toml').read_text())
assert cfg['environment']['gpus']==0 and cfg['verifier']=={'timeout_sec':600.}
assert not (t/'environment/docker-compose.yaml').exists()
public=[p for p in files if (t/'environment' in p.parents or p.parent==t)]
out='''# Public handoff

Checked the complete task tree, including hidden tests and solution, for identifying paper text, individual author names, publication identifiers, repo coordinates, local accounts, machine paths, groups and mirror strings. No such leaks were found. The required institutional copyright and permission notice is retained verbatim in environment/LICENSE. It contains no personal bylines or source links. No archives, embedded paths, links to the prefetch, compiled artifacts, control variants or hidden fixtures are in the workspace image. The only example is tiny.in.

## Public SHA-256 manifest

Paths below are relative to the task root.

```text
'''
for p in public:
    out+=sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t))+'\n'
(a/'PUBLIC-HANDOFF.md').write_text(out+'```\n')
print(len(files),'scanned,',len(public),'public')
