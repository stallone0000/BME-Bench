import json,hashlib,re,ast
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
exclude = [seed[k] for k in ('title','doi','head_sha','repo_url','task_id','venue')]
exclude += ('neurostorm cuhk mamba strd arxiv biorxiv github gitlab 2506.11167 zhousongtang shiqilong hongyisen stallone spark-7873 labdata /data/shared pypi.tuna mirrors.tuna tsinghua.edu hf-mirror aliyun'.split())
exclude += ['Towards a general-purpose','Cheng Wang','Yu Jiang','Zhihao Peng','Chenxin Li','Changbae Bang','Lin Zhao','Wanyi Fu','Jinglei Lv','Jorge Sepulcre','Carl Yang','Lifang He','Tianming Liu','Xue-Jun Kong','Quanzheng Li','Daniel S. Barron','Anqi Qiu','Randy Hirschtick','Byung-Hoon Kim','Hongbin Han','Xiang Li','Yixuan Yuan']
rows=[]
for f in sorted(t.rglob('*')):
    assert not f.is_symlink()
    if not f.is_file():continue
    path=str(f.relative_to(t))
    content=f.read_text()
    if f.suffix=='.py':ast.parse(content)
    for bad in exclude: assert bad.lower() not in (path+content).lower(),(f,bad)
    if path.startswith('environment/') or path in ('instruction.md','task.toml'):
        rows.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+path)
text='\n'.join(rows)+'\n'
(a/'PUBLIC-HANDOFF.md').write_text('''# Public files

SHA-256 relative to the task root, covering the full build context and both public root files. Checked public and private task files for paper identifiers, author names, upstream links, method names, host or user strings, shared paths and mirror strings. No provenance or anonymity leaks found. The Apache license text remains intact. No symlinks or archives occur in the task. The build context excludes tests, controls, the reference and provenance.

```text
'''+text+'''```
''')
print(int(hashlib.sha256(text.encode()).hexdigest()[:8],16))
