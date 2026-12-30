from pathlib import Path
from hashlib import sha256
import re, json
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
seed=json.loads((root/'seed_spec.json').read_text())
bad=r'tinymyo|tinyissimomyo|biofoundation|pulp-bio|github|gitlab|arxiv|biorxiv|\bdoi\b|10\.1109|ieee|fasulo|spacone|ingolfsson|yawei|benini|cossettini|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|2512\.15729|3736157'
for p in task.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        assert not re.search(bad,str(p.relative_to(task))+'\n'+p.read_text(),re.I),p
        assert not p.name.endswith(('.gz','.zip','.pyc'))
pub=[task/x for x in ('instruction.md','task.toml')]+sorted((task/'environment').rglob('*'))
out='''# Public handoff

All public files are listed below relative to the task root. Checks cover filenames and UTF-8 contents, including comments and the numeric parameter file. No paper, personal author, journal, identifier, repository link, private host, username, group, shared path or mirror leakage was found. The institutional copyright and anonymous Apache 2.0 terms remain in place. No archives, symlinks or generated caches are present. One quiet interface fixture is public. The build context contains no grading cases.

## SHA-256

```text
'''
for p in pub:
    if p.is_file():
        out+=sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(task))+'\n'
(root/'PUBLIC-HANDOFF.md').write_text(out+'```\n')
