import ast,json,re,hashlib,tomllib
from pathlib import Path
s=json.loads(Path('seed_spec.json').read_text())
t=Path('../../tasks')/s['task_id']
bad=[s[k] for k in ('title','doi','venue','repo_url','head_sha')]+['Zehua Chen','Yuyang Miao','Liyuan Wang','Luyun Fan','Danilo P. Mandic','Jun Zhu','UniCardio','arxiv','biorxiv','github','gitlab','zhousongtang','shiqilong','hongyisen','stallone','spark-7873','labdata','/data/shared','pypi.tuna','mirrors.tuna','tsinghua.edu','hf-mirror','aliyun','2505.22306','https://','http://']
bad+=['CSDI','wesad','mimic','dropbox','openalex','nature machine intelligence','s42256','2505.22306','huggingface','tuna.tsinghua','pypi.org','nju.edu','ustc.edu','tencent.com']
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
values=ast.literal_eval((t/'tests/limits.py').read_text().split('=',1)[1])
assert values==[[float(v) for v in row.split('|')[2:-1]] for row in open('table')]
assert len(values)==13 and all(len(row)==6 for row in values)
assert all(a<sum(col)/12 for a,col in zip(values[-1],zip(*values[:-1])))
Path('PUBLIC-HANDOFF.md').write_text("""# Public handoff for Round 2

The public task consists of instruction.md, task.toml and the seven files in environment. The image includes a CPU inference library, frozen parameters, a license, a complete device and scoring contract and one shape check. The smoke example carries no quality thresholds.

The grader supplies one observation frame at a time. The incoming radio backlog affects the analog acquisition and burst law. The status packet carries one late bit. Current charge and physical record loss obey separate conservation laws. Forecasts cover ten future beats under a single-use reserve policy. Actual streams use ordinary service throughout. Reset, path replay, small-stream calibration, per-route scores and pooled scores are separate requirements. All numerical conventions and ceilings are in CONTRACT.md. Both translation and gap restoration use the supplied four-slot network. No network access or patient data is required.

The byte scan covered every regular file in the task including the raw parameters. No matches for the checked paper and repository identifiers, personal names, host paths or mirror strings were found. The original license is intact. The public files contain no links to private materials. The scoring table matches the 78 numerical ceilings in the development verifier.

## SHA-256 relative to the task root

```
"""+'\n'.join(rows)+'\n```\n')
print('clean',len(rows),'public files, 78 ceilings, 6 strictly tighter pooled caps')
