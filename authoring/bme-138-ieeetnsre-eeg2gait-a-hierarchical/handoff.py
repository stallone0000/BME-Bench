from pathlib import Path
import re, hashlib, tomllib, ast

root = Path.cwd()
T = root.parents[1] / 'tasks' / root.name
public = [T / 'instruction.md', T / 'task.toml', *sorted((T / 'environment').rglob('*'))]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def clean(p):
    return p.read_text(encoding='utf-8')


bad = re.compile(
    r'EEG2GAIT|GaitGraph|IEEE|tnsre|FuXi|Xi Fu|Rui Liu|Aung Aung|Pulferer|Robinson|M.ller-Putz|'
    r'Guan\b|arxiv|github|bioRxiv|gitlab|doi\b|10\.1109|2504\.03757|zhousongtang|shiqilong|'
    r'hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|'
    r'hf-mirror|aliyun|https?://|nghanwei|MoBI\b|FreDF|HTSR',
    re.I,
)
files = []
for p in sorted(T.rglob('*')):
    assert not p.is_symlink(), p
    assert '__pycache__' not in p.parts and p.suffix != '.pyc', p
    if p.is_dir():
        continue
    files.append(p)
    assert not bad.search(clean(p)), p
    if p.suffix == '.py':
        ast.parse(clean(p))

assert len(files) == 16, files
assert len(public) == 7, public
assert (T / 'environment/graph.py').read_bytes() == (T / 'tests/ref_graph.py').read_bytes()
assert (T / 'environment/trajectory.py').read_bytes() == (T / 'tests/ref_trajectory.py').read_bytes()
config = tomllib.loads(clean(T / 'task.toml'))
assert config['environment']['gpus'] == 0 and 'environment' not in config['verifier']
assert all((T / n).stat().st_mode & 0o111 for n in ('solution/solve.sh', 'tests/test.sh'))

header = '''# Public handoff (Round 2)

All public paths below are relative to the task root. SHA-256 is computed over exact file bytes. The public tree has one minimal interface/causality smoke check (`environment/smoke.py`) and no hidden fixtures. A UTF-8 content scan and AST/integrity review of all 16 task files, including the private verifier and reference solution, found zero paper or personal identity disclosures, URLs, site-specific paths, user or host identifiers, mirror names, archives, bytecode, or symlinks. The mandatory task-directory identifier itself follows the seed. Provenance, controls, and verification logs remain outside the task. CPU-only packaging uses the approved ARM64 base (`bmebench-base-neuro-signal:arm64`) and no Compose override.

| Public file | SHA-256 |
|---|---|
'''
(root / 'PUBLIC-HANDOFF.md').write_text(
    header + ''.join(f'| `{p.relative_to(T)}` | `{digest(p)}` |\n' for p in public),
    encoding='utf-8',
)
print('Wrote PUBLIC-HANDOFF.md with', len(public), 'public files (16 total task files verified).')
