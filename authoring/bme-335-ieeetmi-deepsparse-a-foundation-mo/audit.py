import hashlib, json, re, sys
from pathlib import Path
from importlib.metadata import version
from harbor.models.task.task import Task
a = Path(__file__).resolve().parent
root = a.parents[1]/'tasks'/json.load(open(a/'seed_spec.json'))['task_id']
task = Task(root)
assert task.config.environment.gpus == 0
assert task.config.verifier.timeout_sec == 600
assert (root/'environment/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
for name in ('tests/test.sh','solution/solve.sh'):
    assert (root/name).stat().st_mode & 0o111
pattern = re.compile(r'deepsparse|hyvip|dual.dimensional cross.scale|yiqun|jixiang|hualiang|jiewen|jiarong|yi zhang|xiaomeng|ieee|\btmi\b|arxiv|biorxiv|github|gitlab|10\.1109|2505\.02628|\bdoi\b|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|https?://|xmed-lab|a055aba3',re.I)
out=[]
for p in sorted(root.rglob('*')):
    assert not p.is_symlink()
    if p.is_dir():continue
    text = p.read_text()
    assert not pattern.search(text),p
    if p.suffix=='.py':compile(text,str(p),'exec')
    if p.parent.name=='environment' or p.parent==root:
        out.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(root)))
(a/'PUBLIC-HANDOFF.md').write_text(f"""# Public handoff

Harbor {version('harbor')} loaded the task and validated its verifier paths. The CPU-only task needs the authorized ARM64 imaging base. Only the blank smoke fixture is public.

Reviewed the task tree for paper identifiers, author names, method names, remote links, private paths, account and host identifiers, and mirror references. No prohibited provenance or anonymity leaks were found. The institution-only MIT notice remains intact. No archives or links are distributed. The following SHA-256 manifest covers every public file, relative to the task root.

```text
"""+'\n'.join(out)+'\n```\n')
print(version('harbor'),len(out),'public files')
