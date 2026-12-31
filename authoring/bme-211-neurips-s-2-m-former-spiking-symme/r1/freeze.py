from pathlib import Path
import hashlib,ast,re
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
pub=sorted([t/'instruction.md', t/'task.toml',*(t/'environment').glob('*')])
digest=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert (t/'environment/circuit.py').read_bytes()==(t/'tests/ref_circuit.py').read_bytes()
for p in t.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        assert not re.search(r's2m|branchformer|symmetric mix|neurips|arxiv|github|https?://|shiqilong|hongyisen|spark-7873|labdata|/data/shared|mirror\.com',p.read_text(),flags=re.I),p
        if p.suffix=='.py': ast.parse(p.read_text())
s=(t/'tests/verify.py').read_text()
assert digest(t/'environment/receive.py') in s
m=b'    # Editable receiver starts here'
assert hashlib.sha256((t/'environment/circuit.py').read_bytes().split(m)[0]+m).hexdigest() in s
rows=[list(map(float,line.strip('|').split('|')[1:])) for line in (t/'environment/CONTRACT.md').read_text().splitlines() if re.match(r'^\| [A-Z].*?\| 0\.',line)]
d={v.targets[0].id:ast.literal_eval(v.value) for v in ast.parse(s).body if isinstance(v,ast.Assign) and v.targets[0].id.endswith('CAPS')}
assert "average the ten recordings" in (t/"environment/CONTRACT.md").read_text() and "REPEATS = 10" in (t/"tests/workloads.py").read_text()
assert len(rows)==7 and rows==[list(r.values()) for r in [d['POOLED_CAPS'],*d['INDIVIDUAL_CAPS'].values()]]
def manifest(paths):
    return ''.join(f'{digest(p)}  {p.relative_to(t)}\n' for p in paths)
(a/'PUBLIC-HANDOFF.md').write_text('''# Anonymous receiver handoff, round 1

The table in the contract defines six losses and seven sets of ceilings. The environment contains only a minimal smoke check. Use the frozen circuit for the decoder responses and preserve the receiver driver. All seven public files are listed by SHA-256 relative to the task root.

```
'''+manifest(pub)+'''```
''')
(a/'r1/frozen.sha256').write_text(manifest(sorted(p for p in t.rglob('*') if p.is_file())))
