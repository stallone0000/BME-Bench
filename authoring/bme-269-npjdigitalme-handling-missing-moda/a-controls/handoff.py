from pathlib import Path
import hashlib,re,ast,json
here=Path(__file__).resolve().parent
base=here.parent
t=base.parents[1]/'tasks'/base.name
paths=sorted((t/'environment').iterdir())+[t/'instruction.md',t/'task.toml']
assert len(paths)==8
hashes=[]
for p in paths:
    assert not re.search(r'(?i)github|arxiv|doi\.org|/home/|/data/|bme-269|modelscope|mirror|shiqilong|hongyisen|spark-7873|ruffini|npj digital|handling missing modalities|fruffini|10\.1038|2601\.10386',p.read_text()),p
    hashes.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}')
assert (t/'environment/backbone.py').read_bytes()==(t.parents[1]/'easy-pool'/(base.name+'__round-1')/'environment/backbone.py').read_bytes()
constants={x.targets[0].id:ast.literal_eval(x.value) for x in ast.parse((t/'tests/verify.py').read_text()).body if isinstance(x,ast.Assign) and isinstance(x.value,ast.Dict)}
assert dict(pooled=constants['POOLED_LIMITS'],**constants['REGIME_LIMITS'])==json.loads((here/'caps.json').read_text())
for path in list((t/'tests').glob('*.py'))+list((t/'environment').glob('*.py')):
    compile(path.read_text(),str(path),'exec')
(base/'PUBLIC-HANDOFF.md').write_text("""# Round 2 public handoff

One offline CPU task starts at the cached descriptor boundary. The editable survival module feeds a frozen masked multimodal model. The contract covers the aligned quality-control and patient batches, the observation model and missingness, both restoration interfaces, the Cox calibration checks and all five paired errors. The limits apply both to the pooled result and separately within each of four regimes. The public smoke check covers only the interface.

Use the public files listed below for independent review. The image contains no evaluation data. Include the accompanying attribution outside the blinded workspace for authorized noncommercial distribution.

## Public file SHA-256 digests

Paths are relative to the task root.

```
"""+'\n'.join(hashes)+'\n```\n')
