from pathlib import Path
import hashlib,json,re,os
here=Path(__file__).resolve().parent
task=here.parents[1]/'tasks'/here.name
public=sorted([task/'instruction.md',task/'task.toml']+[p for p in (task/'environment').rglob('*') if p.is_file()])
restricted=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|https?://|arxiv|biorxiv|10\.1007|s10237|oubiomech|osaka|mechanobiology|biphasic modeling framework|\bdoi\b|c5856f98'
for p in task.rglob('*'):
    assert not p.is_symlink()
    if not p.is_file(): continue
    s=str(p.relative_to(task))+'\n'+p.read_text()
    assert not re.search(restricted,s,re.I),p
    if p != task/'solution/LICENSE':
        assert not re.search('Fujiwara|Otani|Sugita|Wada|Tomohiro|Takeo|Shukei|Shigeo',s,re.I),p
assert (task/'solution/LICENSE').read_bytes()==(here/'upstream-repo/LICENSE').read_bytes()
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
for line in (task/"tests/public.sha256").read_text().splitlines():
    expected,name=line.split()
    assert digest(task/'environment'/name)==expected
lines=[digest(p)+'  '+str(p.relative_to(task)) for p in public]
(here/'PUBLIC-HANDOFF.md').write_text(f"""# Public handoff for round 1

The public set contains {len(public)} files. SHA-256 covers every regular file under environment plus the task instruction and manifest. Paths are relative to the task root. The scan of paths and UTF-8 contents found zero public provenance or anonymity leaks. No links, archives, binaries, build products, hidden suite, answer keys or external references are included in the public set. The private solution contains the unmodified named MIT notice. Preserve it with the complete task bundle.

```text
"""+'\n'.join(lines)+'\n```\n')
print('verified',len(public))
