"""Check task bytes, source identity, thresholds, and anonymous public handoff."""
import ast, hashlib, json, re, subprocess, tomllib
from pathlib import Path

a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
source = a/'upstream-repo'
seed=json.loads((a/'seed_spec.json').read_text())
assert subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()==seed['head_sha']
def forward(path,name):
    code=ast.parse(path.read_text())
    cls=next(x for x in code.body if isinstance(x,ast.ClassDef) and x.name==name)
    return ast.dump(next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='forward'))
for mod,name in [('Connect_gen','MoELayer_time'),('Connect_gen_f','MoELayer')]:
    assert forward(source/'Network/FC_SC_gen/models'/(mod+'.py'),name)==forward(t/'environment/experts.py',name)
    print(name,'forward matches')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name in ['acquisition.py','experts.py','Connect_gen.py','Connect_gen_f.py']:
    path=Path('environment')/name
    if name in ('acquisition.py','experts.py'):
        assert sha(t/path) in (t/'tests/worker.py').read_text()
metadata=tomllib.loads((t/'task.toml').read_text())
assert metadata['environment']['allow_internet'] is False
assert metadata['environment']['gpus']==0
public=[]; allfiles=[]
excluded=r'shiqilong|hongyisen|stallone|tuna|tsinghua|aliyun|gitlab|biorxiv|digital medicine|Jiaqi Wang|Yi Zhong|Zhenxi Song|Leilei Zhao|Liling Li|Yichen Wei|Lingyan Liang|Shuqiang Wang|Baiying Lei|Demao Deng|BrainCSD|sxr3015|github|arxiv|doi\.org|10\.1038|2511\.05630|s41746|npj|Xiongri|Zhiguo|zhousong|labdata|spark-|/home/|/data/shared|/mnt/|/root/|https?://|mirror|prefetched|HARBOR|easy.pool|bme-117|bme26-|1f42c85d|[a-zA-Z0-9_]+@[a-zA-Z0-9_]+\.(?:edu|cn|com|org|net|sg)\b'
for path in sorted(t.rglob('*')):
    assert not path.is_symlink()
    if path.is_dir():continue
    rel=path.relative_to(t)
    body=path.read_text()
    assert '\0' not in body
    for item in [str(rel),body]:
        bad=re.search(excluded,item,re.I)
        assert not bad,(rel,bad.group() if bad else '')
    if path.suffix=='.py': ast.parse(body)
    entry=f'{sha(path)}  {rel}\n'
    allfiles.append(entry)
    if rel.parts[0] not in ['tests','solution']:public.append(entry)
assert len(public)==9 and len(allfiles)==17
tree=ast.parse((t/'tests/evaluate.py').read_text())
limits=ast.literal_eval(next(n.value.args[0] for n in tree.body if isinstance(n,ast.Assign) and n.targets[0].id=='limits'))
contract=(t/'environment/CONTRACT.md').read_text()
assert len(limits)==11
for i,row in enumerate(limits):
    label='R%02d'%(i+1) if i<10 else 'Pooled'
    assert len(row)==6 and '| '+label+' | '+' | '.join('%.6f'%v for v in row)+' |' in contract
for path in (a/'b-controls/blind2/strong').glob('*.py'):
    assert sha(path)==sha(a/'a-controls/strong_competent_baseline'/path.name)
(a/'r3-freeze.sha256').write_text(''.join(allfiles))
(a/'PUBLIC-HANDOFF.md').write_text('''# Round 3 public handoff

These nine SHA-256 entries cover the solver-facing task relative to its root. The offline CPU image copies only the Python modules and contract in the environment directory. The single miniature call checks schema and finiteness. The contract contains the complete acceptance table, including 60 regime and six pooled ceilings.

The full tree contains 17 UTF-8 text files. The audit checked file names and contents for source identifiers, publication details, personal and local paths, mirror strings and links. No matches, archives or symlinks were found. The independent verifier should use this handoff for the new round. Earlier audit files describe the archived round.

```text
'''+''.join(public)+'```\n')
print('17 text files checked, 9 public entries, 66 exact limits')
with (a/'PUBLIC-HANDOFF.md').open('a') as f: f.write('\n'+(a/'r3/workload.md').read_text())
