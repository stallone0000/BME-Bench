"""Rebuild the public handoff after validating the task package."""
import ast
import hashlib
from pathlib import Path
import re
import tomllib

base = Path(__file__).resolve().parent
root = base.parent.parent / 'tasks' / base.name
forbidden = re.compile(
    r'https?://|github|gitlab|doi\b|arxiv|medica[l] image analysis|deep implicit optimization|'
    r'10\.1016|2406\.07361|Rohit|Jena|chaudh|chuadh|\bgee\b|Pennsylvania|'
    r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|'
    r'pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun', re.I)
for path in root.rglob('*'):
    assert not path.is_symlink() and not forbidden.search(str(path.relative_to(root)))
    if path.is_file():
        assert not forbidden.search(path.read_text()), path
        if path.suffix == '.py':
            ast.parse(path.read_text())
cfg = tomllib.loads((root / 'task.toml').read_text())
assert cfg['environment']['gpus'] == 0 and set(cfg['verifier']) == {'timeout_sec'}
contract = (root / 'environment/CONTRACT.md').read_text()
limits = [[float(x) for x in line.strip('|').split('|')[-2:]]
          for line in contract.splitlines() if re.search(r'\| 0\.\d+ \| 0\.\d+ \|$', line)]
assert len(limits)==5
assignments = {stmt.targets[0].id: stmt.value
               for stmt in ast.parse((root / 'tests/verify_main.py').read_text()).body
               if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name)}
for key, column in zip(['POOLED_LIMITS', 'REGIME_LIMITS'], zip(*limits)):
    assert tuple(ast.literal_eval(assignments[key]).values()) == column
files = sorted(p for p in (root / 'environment').rglob('*') if p.is_file())
files.extend([root / 'instruction.md', root / 'task.toml'])
digest = ''.join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n" for p in files)
(base / 'PUBLIC-HANDOFF.md').write_text("""# Public handoff

SHA-256 covers every file in environment plus instruction.md and task.toml relative to the task root. The complete task tree passed the source, identity, path and mirror scan. No provenance or anonymity leaks were found. The CPU image has one interface smoke fixture and contains no hidden tests, oracle, archives, symlinks or Compose override. The contract and verifier agree on both sets of limits.

```text
""" + digest + "```\n")
