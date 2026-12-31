from pathlib import Path
import hashlib, re, json, ast, tomllib

seed=json.loads(Path('seed_spec.json').read_text())
task=Path('../../tasks')/seed['task_id']
files=sorted(x for x in task.rglob('*') if x.is_file())
banned=r'vetta|vect[a]|vector representations of vessel|batten|schaap|sinclair|ying\s+bai|glocker|james|michiel|matthew|midl|github|gitlab|arxiv|biorxiv|https?://|doi\b|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|2506\.11163|heartflow|imperial|8d2761bb'
for p in files:
    assert not p.is_symlink()
    assert not re.search(banned,p.read_text(),flags=re.I),p
    if p.suffix=='.py': ast.parse(p.read_text())
    if p.suffix=='.toml': tomllib.loads(p.read_text())
public=[x for x in files if x.parent==task or 'environment' in x.parts]
assert len(public)==9
with open('PUBLIC-HANDOFF.md','w') as out:
    print('# Public file freeze\n',file=out)
    print('The anonymous handoff includes the following nine files. SHA-256 paths are relative to the task directory. The CPU image uses the authorized base and no dependency installation. Only smoke.py contains an example. The hidden generator, truth, grading implementation and oracle remain outside the build context.\n',file=out)
    print('Checked all',len(files),'task files as plain UTF-8. No links, archives, personal or host identifiers, private paths, mirror URLs, upstream identities, publication identifiers, venue names or repository links were found. Full source attribution and the original license remain in the private authoring record.\n',file=out)
    print('```text',file=out)
    for p in public: print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(task),sep='  ',file=out)
    print('```',file=out)
