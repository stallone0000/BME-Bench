from pathlib import Path
import ast, hashlib, json, re, subprocess, tomllib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
env=t/'environment'
pub=sorted([t/'instruction.md',t/'task.toml']+[f for f in env.rglob('*') if f.is_file()])
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
spec=json.loads((a/'seed_spec.json').read_text())
assert all((a/x).is_symlink() for x in ('paper.txt','paper.pdf','upstream-repo'))
assert subprocess.check_output(['git','-C',str(a/'upstream-repo'),'rev-parse','HEAD'],text=True).strip()==spec['head_sha']
assert (t/'tests/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
settings=tomllib.loads((t/'task.toml').read_text())
assert settings['environment']['gpus']==0 and (env/'Dockerfile').read_text().splitlines()[0]=='FROM '+spec['base_image']
assert not (env/'docker-compose.yaml').exists()
private=re.compile(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun',re.I)
attrib=re.compile(r'Tingyang|Ekbote|Morozov|Herrera|Jiashuo|Dominguez|Novello|Lashuel|Frossard|Ascoli|La Manno|Brbi|\bluna\b|epfl|github|gitlab|arxiv|doi\b|10\.1038|s41592|nature methods|tissue reconstruction with generative ai|https?://',re.I)
for p in t.rglob('*'):
    assert not p.is_symlink()
    if not p.is_file(): continue
    rel=str(p.relative_to(t))
    data=rel+'\n'+p.read_text()
    assert not private.search(data),rel
    if rel!='tests/LICENSE':
        assert not attrib.search(data),rel
    if p.suffix=='.py': ast.parse(p.read_text())
    if p.suffix=='.sh':
        assert p.stat().st_mode & 0o111
        subprocess.run(['bash','-n',p],check=True)
    assert p.suffix not in ('.gz','.zip','.pyc')
limits={}
exec((t/'tests/limits.py').read_text(), limits)
for m in ['STARTER','LOCKED']:
    for k,h in limits[m].items(): assert digest(env/k)==h
assert "0.01164 or 0.01258" in (env/"CONTRACT.md").read_text() and limits["STANDARD_RECOIL"]==0.01164
lines=[l for l in (env/'CONTRACT.md').read_text().replace('0.01164 or ','').splitlines() if re.search(r'\| 0\.\d+ \| 0\.\d+ \|',l)]
assert [[float(l.split('|')[k]) for l in lines] for k in (2,3)]==[limits['POOLED'],limits['WORST']]
s='''# Public handoff

The following are the complete public inputs, relative to the task root. SHA-256 is computed over the file bytes.

```text
'''+''.join(f'{digest(p)}  {p.relative_to(t)}\n' for p in pub)+'''```

The public corpus was inspected and scanned for publication and project identifiers, names, links, host and account details, local storage paths and mirror URLs. Zero public provenance or anonymity matches. No archives, external symlinks or compiled caches. The whole task passed the private host and mirror scan. The upstream MIT notice is retained in verifier-only tests/LICENSE outside the public image. The image is CPU-only with a single small interface smoke test. The private verifier and reference are excluded from the Docker context.
'''
(a/'PUBLIC-HANDOFF.md').write_text(s)
print(s)
