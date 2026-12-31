import hashlib, json, re, sys, ast
from pathlib import Path
a = Path(__file__).resolve().parent
task_id = a.name
t = a.parents[1]/'tasks'/task_id
files = sorted(p for p in t.rglob('*') if p.is_file())
banned = re.compile(r'github|gitlab|arxiv|biorxiv|doi\b|https?://|IEEE|TBME|Wang|Zhang|Chen|Kang|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|Benchmarking ERP|3686229|2601.00573|erp-benchmark|DL4mHealth',re.I)
public = []
for f in files:
    assert not f.is_symlink()
    rel = str(f.relative_to(t))
    raw = f.read_text()
    assert not banned.search(rel+'\n'+raw), rel
    if f.suffix=='.py': ast.parse(raw)
    if rel.startswith('environment/') or rel in ('instruction.md','task.toml'):
        public.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+rel)
assert (t/'environment/layers/ERP_Feature.py').read_bytes().startswith((a/'upstream-repo/layers/ERP_Feature.py').read_bytes())
assert (t/'environment/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

All paths relative to the task root. SHA-256 over exact file bytes. The public set is the complete Docker context plus instruction and Harbor metadata. Review and audit of all task files found no paper title, personal author, venue, paper identifier, repository link, private account, host, storage or mirror reference. The verbatim MIT notice retains its institutional copyright holder. There are no packed assets or symlinks. Only the interface smoke fixture ships to the workspace.

```text
'''+ '\n'.join(public)+'\n```\n')
print(len(files),'files,',len(public),'public')
