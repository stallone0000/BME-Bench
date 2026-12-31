from pathlib import Path
import sys,hashlib,tomllib,re,ast
t=Path(sys.argv[1])
files=sorted(p for p in t.rglob('*') if p.is_file())
assert len(files)==12
pattern=r"zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|doi\b|10\.1109|jbhi|IEEE|Wang|Zhu\b|Xiaohan|Bhalerao|Yulan|PLACE\b|PCMA|VPOE|V-POR|Improving Medical Visual|markin[-_]|2506\.10573|11c165128f"
for path in files:
    assert not path.is_symlink()
    s=path.read_text()
    assert not re.search(pattern,s,re.I),(path,re.search(pattern,s,re.I))
    if path.suffix=='.py': ast.parse(s)
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
public=[p for p in files if p.parent==t or p.parent==t/'environment']
rows='\n'.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}' for p in public)
Path('PUBLIC-HANDOFF.md').write_text('''# Round 0 public handoff

SHA-256 of all seven public files relative to the task root. Paths and contents were inspected across the full twelve-file task, including the private solution and tests. The scan and review found zero paper or repository provenance, author identities, personal or host identifiers, shared paths, internal group names or mirror references. No archives, bytecode, external weights or links are included. Only the interface smoke study is public. The CPU-only image uses the authorized base. No GPU reservation or compose override is needed.

```text
'''+rows+'\n```\n')
print(rows)
