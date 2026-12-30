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
assert subprocess.check_output(['git','-c','safe.directory='+str((a/'upstream-repo').resolve()),'-C' ,str(a/'upstream-repo'),'rev-parse','HEAD'],text=True).strip()==spec['head_sha']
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
for m in ['STARTER_EDITABLE_SHA256','IMMUTABLE_SHA256']:
    for k,h in limits[m].items(): assert digest(env/k)==h
lines=[l for l in (env/'CONTRACT.md').read_text().splitlines() if l.count('|')==7 and re.match(r'^\| (?:[1-6]|Pool) \| ',l)]
assert [[float(x) for x in l.split('|')[2:-1]] for l in lines]==[list(item.values()) for item in limits['REGIME_CEILINGS']+[limits['POOLED_CEILINGS']]]
import csv
with (a/'upstream-repo/example/example_result/metadata_true.csv').open() as fd:
    rows=list(csv.DictReader(fd))
classes=sorted(set(r["cell_class"] for r in rows))
assert len(rows)==3780 and len(classes)==22
assert (t/'tests/geometry.csv').read_text()==''.join(f"{r['coord_X']},{r['coord_Y']},{classes.index(r['cell_class'])}\n" for r in rows)
assert len(pub)==10
s='''# Round 2 public handoff

The following are the complete public inputs, relative to the task root. SHA-256 is computed over the file bytes.

```text
'''+''.join(f'{digest(p)}  {p.relative_to(t)}\n' for p in pub)+'''```

The public corpus was inspected and scanned for publication and project identifiers, names, links, host and account details, local storage paths and mirror URLs. Zero public provenance or anonymity matches. No archives, external symlinks or compiled caches. The whole task passed the private host and mirror scan. The upstream MIT notice is retained in verifier-only tests/LICENSE outside the public image. The task runs on CPU with a single small interface smoke test. The private verifier and reference are excluded from the Docker context.
'''
(a/'PUBLIC-HANDOFF.md').write_text(s)
print(s)
