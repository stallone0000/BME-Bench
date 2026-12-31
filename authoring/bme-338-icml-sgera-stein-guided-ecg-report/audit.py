from pathlib import Path
import sys,re,json,hashlib,ast
from harbor.models.task.task import Task
t=Path(sys.argv[1])
config=Task(t).config
assert not config.environment.gpus and not config.verifier.environment
assert config.environment.cpus==2 and config.verifier.timeout_sec==600
public=[t/'instruction.md',t/'task.toml']+sorted((t/'environment').rglob('*'))
for p in t.rglob('*'):
    assert not p.is_symlink()
    if p.is_dir(): continue
    assert not re.search(r'stein|sgera|icml|chen26|jian chen|ngai|wenhao|zewei|jinfeng|yipeng|running zhao|shuai wang|shiqilong|hongyisen|zhousongtang|stallone|labdata|spark-7873|github|gitlab|/data/shared|arxiv|doi\b|biorxiv|tuna|tsinghua|hf-mirror|aliyun|https?://|10\.\d{4,}/',p.read_text(),re.I),p
    if p.suffix=='.py':ast.parse(p.read_text())
code=(t/'environment/utils_builder.py').read_bytes().split(b'# Editable projection layer')[0]
assert hashlib.sha256(code).hexdigest() in (t/'tests/verify.py').read_text()
header="""# Public handoff

Harbor parsed the hard T01_BSP CPU configuration. The only public smoke is a single in-memory schema fixture. No provenance or anonymity leaks found in the task contents on review and string scan. Checked names, source links, title and method identifiers, publication identifiers, host and local paths, group and user identifiers, and mirror strings. The assigned directory slug is external to the public file contents. No symlinks or archives in the task.

SHA-256, relative to the task root

```
"""
Path('PUBLIC-HANDOFF.md').write_text(header+''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t))+'\n' for p in public if p.is_file())+'```\n')
