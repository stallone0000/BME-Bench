import json,re,hashlib,tomllib
from pathlib import Path
s=json.loads(Path('seed_spec.json').read_text())
t=Path('../../tasks')/s['task_id']
bad=[s[k] for k in ('title','doi','venue','repo_url','head_sha')]+['Zehua Chen','Yuyang Miao','Liyuan Wang','Luyun Fan','Danilo P. Mandic','Jun Zhu','UniCardio','arxiv','biorxiv','github','gitlab','zhousongtang','shiqilong','hongyisen','stallone','spark-7873','labdata','/data/shared','pypi.tuna','mirrors.tuna','tsinghua.edu','hf-mirror','aliyun','2505.22306','https://','http://']
rows=[]
for f in sorted(t.rglob('*')):
    assert not f.is_symlink()
    if f.is_dir(): continue
    data=f.read_bytes()
    hits=[k for k in bad if k.lower().encode() in data.lower()]
    assert not hits,(f,hits)
    assert f.suffix not in {'.zip','.gz','.pyc'}
    if f.suffix=='.py': compile(data,str(f),'exec')
    if f.suffix=='.toml': tomllib.loads(data.decode())
    if f.parent==t or f.parent.name=='environment':
        rows.append(hashlib.sha256(data).hexdigest()+'  '+str(f.relative_to(t)))
assert len(rows)==9
assert (t/'environment/LICENSE').read_bytes()==Path('upstream-repo/LICENSE').read_bytes()
assert (t/'environment/CONTRACT.md').read_text().endswith(Path('table').read_text())
Path('PUBLIC-HANDOFF.md').write_text("""# Public handoff

CPU-only ARM64 task. The public boundary is instruction.md, task.toml and every regular file under environment. The image installs the inference core, fixed parameters, contract, license and one shape-only smoke example. There are no links into private sources. Tests, answers, calibration and control evidence remain outside the public boundary.

A case-insensitive whole-tree byte scan, including the frozen parameter file, found zero paper identifiers, citation or author strings, project names, source links, personal usernames, machine/group identifiers, shared paths or prohibited mirrors. The required MIT notice is preserved verbatim. No archive metadata or bytecode is shipped. The numerical limits in the contract agree with the grading table.

## SHA-256 relative to task root

```
"""+'\n'.join(rows)+'\n```\n')
print('clean',len(rows),'public files')
