import hashlib, json, re, tomllib
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
meta=tomllib.loads((t/'task.toml').read_text())
assert meta['environment']['gpus']==0 and 'environment' not in meta['verifier']
assert (t/'tests/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
s=(a/'upstream-repo/dXdTDAE.m').read_text().splitlines()
f=[line.split('%')[0].rstrip() for line in s[23:88]+s[114:273]]
assert [line for line in f if line]==(t/'environment/dXdTDAE.m').read_text().splitlines()
print(len([line for line in f if line]),'retained lines')
for line in (t/'tests/immutable.txt').read_text().splitlines():
    expected,name=line.split()
    assert sha(t/'environment'/name)==expected
for p in t.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        assert p.suffix not in ('.gz','.zip','.tar','.pyc','.so','.mat','.pdf','.npz')
        text=p.read_text()
        assert not re.search(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|github|gitlab|10\.1038|doi\.org|medrxiv|biorxiv|arxiv|digital twins|npj digital|s41746|triseg',text,re.I),p
        if p.name!='LICENSE':
            assert not re.search(r'\b(Gu|Feng|Meyer|Ježek|Jezek|Zhang|Catalan|Miller|Schenk|Sturgess|Uceda|Li|Wittrup|Hua|Carlson|Tang|Raza|Najarian|Hummel|Beard)\b',text,re.I),p
public=sorted([p for p in (t/'environment').rglob('*') if p.is_file()]+[t/'task.toml',t/'instruction.md'])
with (a/'PUBLIC-HANDOFF.md').open('w') as out:
    out.write('''# Public handoff

SHA-256 digests relative to the task root. The agent-visible surface passed the paper, author, venue, identifier, link, account, hostname, path and mirror scan. The entire task was checked for machine identifiers, private paths, mirrors, repository links, publication identifiers, symlinks and packaged payloads. The required license notice is in the verifier-only directory and must stay with the package. No paper, patient payload, private fit, hidden fixture or source metadata is copied into the image.

```text
''')
    for p in public:
        out.write(sha(p)+'  '+str(p.relative_to(t))+'\n')
    out.write('```\n')
print(len(public),'public hashes')
