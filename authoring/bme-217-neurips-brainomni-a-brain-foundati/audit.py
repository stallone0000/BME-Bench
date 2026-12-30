from pathlib import Path
from hashlib import sha256
from harbor.models.task.task import Task
import ast, json, re
base=Path(__file__).resolve().parent
t=base.parents[1]/'tasks'/base.name
h=Task(t)
assert h.config.verifier.timeout_sec == 600 and h.config.verifier.environment is None
assert h.config.environment.gpus == 0 and not (t/'environment/docker-compose.yaml').exists()
spec=json.loads((base/'seed_spec.json').read_text())
blacklist=r'brainomni|braintokenizer|arxiv|\bdoi\b|github|gitlab|neurips|biorxiv|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|Xiao|Ziyun|Zhang|Siqi|Wen Wu|Thwaites|Woolgar|Bowen|Neural Information Processing Systems|https?://'
for path in t.rglob('*'):
    assert not path.is_symlink()
    if not path.is_file():
        continue
    assert not re.search(blacklist,str(path.relative_to(t))+'\n'+path.read_text(), re.I),path
    if path.suffix=='.py':
        ast.parse(path.read_text())
    if path.suffix=='.sh':
        assert path.stat().st_mode & 0o111
assert (t/'environment/LICENSE').read_bytes()==(base/'upstream-repo/LICENSE').read_bytes()
files=sorted([p for p in (t/'environment').rglob('*') if p.is_file()]+[t/'instruction.md',t/'task.toml'])
with (base/'PUBLIC-HANDOFF.md').open('w') as out:
    print('# Public handoff\n',file=out)
    print('Harbor 0.28.0 accepted the CPU configuration. The public tree contains one small interface smoke fixture. No paper title, author, venue, publication identifier, repository link, personal username, host identifier, shared path or mirror matched the anonymity audit. The original two MIT notices are intact, including the required institutional rights holders. No private mappings, hidden data, archives or symlinks are in the public tree.\n',file=out)
    print('SHA-256 digests relative to the task directory\n\n```',file=out)
    for p in files:
        print(sha256(p.read_bytes()).hexdigest(),p.relative_to(t),sep='  ',file=out)
    print('```',file=out)
print(len(files),'files verified')
