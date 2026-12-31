"""Verify the upstream extraction, anonymization and public inventory."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess

a = Path(__file__).resolve().parent
task = a.parents[1] / 'tasks' / a.name
seed = json.loads((a/'seed_spec.json').read_text())
repo = (a/'upstream-repo').resolve()
assert subprocess.check_output(['git','-c',f'safe.directory={repo}','-C',repo,'rev-parse','HEAD'], text=True).strip() == seed['head_sha']
for module, start, end in [('ecg_data',55,93), ('ecg_loss',47,67)]:
    lines = (repo/'NegCLIP'/f'{module}_detail.py').read_bytes().splitlines(keepends=True)
    extracted = b''.join(lines[start-1:end])
    assert extracted in (task/'environment'/f'{module}.py').read_bytes(), module
    print(module, start, end, 'exact')
prohibited = re.compile(r'kwak|sabuncu|nizam|richter|uriel|\bokin\b|\bliu\b|midl|cornell|overread_ecg|github|gitlab|biorxiv|arxiv|\bdoi\b|beyond machine interpretation|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|https?://',re.I)
public = []
files = 0
for f in sorted(task.rglob('*')):
    path = f.relative_to(task)
    assert not f.is_symlink() and not prohibited.search(str(path)), path
    if f.is_dir():
        continue
    content = f.read_text()
    assert f.is_file() and '\0' not in content and not prohibited.search(content), path
    files += 1
    if path.parts[0]=='environment' or len(path.parts)==1:
        public.append(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {path}')
assert len(public)==10
limits = [ast.literal_eval(n.value) for n in ast.parse((task/'tests/b_grade.py').read_text()).body if isinstance(n,ast.Assign) and n.targets[0].id.endswith('_LIMITS')]
rows = re.findall(r'([≤≥]) (0\.\d+) \| ([≤≥]) (0\.\d+)', (task/'environment/CONTRACT.md').read_text())
assert len(rows)==5
for i,lim in enumerate(limits):
    assert [({'≤':'<=','≥':'>='}[row[2*i]], float(row[2*i+1])) for row in rows]==list(lim.values())
print(files,'files checked,',len(public),'public files. Contract and grader thresholds match.')
(a/'PUBLIC-HANDOFF.md').write_text(f'''# Public handoff

The repair preserves the CPU-only ARM64 image, root account, fixed modules and single interface smoke batch. Only the contract changed among the public files. The task tree contains {files} regular UTF-8 text files and no symlinks or archives. The content and relative paths passed the Day-1 audit for publication identifiers, author and venue names, repository URLs, user and host identities, internal paths, groups and mirrors. The verifier and oracle stay outside the build context.

## SHA-256 inventory

Run `sha256sum -c` on the following lines from the task directory.

```
'''+'\n'.join(public)+'\n```\n')
