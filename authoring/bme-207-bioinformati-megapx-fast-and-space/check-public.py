from pathlib import Path
import hashlib,re,json,sys,importlib.util
root=Path(__file__).resolve().parent
t=root.parents[1]/'tasks'/root.name
public=sorted([t/'instruction.md',t/'task.toml',*(p for p in (t/'environment').rglob('*') if p.is_file())])
assert len(public)==11
deny=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun'
paper=r'megapx|megax|lutfi|holstein|andreotti|muth\b|ahmad|bioinformatics|bioRxiv|arXiv|10\.1093|10\.1101|btag134|648734|github|gitlab|rki-mf2|dcb18464|https?://|doi\b'
for f in t.rglob('*'):
    assert not f.is_symlink()
    if not f.is_file():continue
    assert not re.search(deny,f.read_text(),re.I),f
    if f!=t/'tests/NOTICE':
        assert not re.search(paper,f.read_text(),re.I),f
assert (t/'tests/NOTICE').read_bytes()==(root/'upstream-repo/LICENSE').read_bytes()
hashes='\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(t).as_posix() for p in public)
(root/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

The eleven public files below passed inspection for provenance and anonymity leaks. No publication, author, upstream alias, remote URL, identifier, local account, shared path, host or mirror marker was found in this surface. The image copies only the starter, contract, build file and one framing smoke. All packaged files were checked for local infrastructure identifiers. The required original MIT notice stays with the hidden verifier in tests/NOTICE, outside the public image. Retain it with the benchmark bundle.

SHA-256 digests use paths relative to the task root.

```
'''+hashes+'\n```\n')
print(hashes)
