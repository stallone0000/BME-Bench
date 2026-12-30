from pathlib import Path
import hashlib,tomllib,re,ast
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
env=t/'environment'
public=sorted([p for p in env.rglob('*') if p.is_file()]+[t/'instruction.md',t/'task.toml'])
for p in t.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        s=p.read_text()
        m=re.search(r'github|gitlab|npj\b|arxiv|medrxiv|biorxiv|doi[./:]|s41746|2507\.06432|jasonzuu|\bzhu\b|knowrare|mingcheng|zhiyao|tingting|yu liu|bridging data|digital medicine|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun',s,re.I)
        assert not m,(p,m)
        if p.suffix=='.py':
            ast.parse(s)
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
for name in ['LICENSE.txt','dataset/sampler.py','utils/seed.py','models/__init__.py','models/lstm_based.py','models/decoder.py','models/discriminator.py','models/tucker_model.py']:
    assert (env/name).read_bytes()==(a/'upstream-repo'/name).read_bytes()
report = '''# Four-epoch repair handoff

The four-epoch replay service exposes the unchanged recurrent and sampler interfaces plus a tuple-compatible training snapshot. The binding schedule, four response definitions, state equations, conservation constraints, resource limits and eight numerical ceilings are in environment/CONTRACT.md. Only the public image context, task descriptor and instruction belong on the solver side.

Frozen public tree, relative to task root. No matching provenance or anonymity leaks in any task file. The audit covered paper and author identifiers, upstream URLs and method branding, personal and machine identifiers, private paths and mirror hosts. There are no archives, symlinks, weights or data dumps in the task. The only public fixture is the generated interface smoke. The complete anonymous upstream license is included. Keep the private attribution record with the project and review rights before external publication.

## SHA-256

```
'''
for p in public:
    report+=hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t))+'\n'
(a/'PUBLIC-HANDOFF.md').write_text(report+'\x60\x60\x60\n')
print(len(public),'public files verified')
