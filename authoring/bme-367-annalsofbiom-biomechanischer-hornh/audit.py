from pathlib import Path
import re,hashlib,tomllib,ast
base=Path(__file__).resolve().parent
t=base.parents[1]/'tasks'/base.name
banned=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|\bdoi\b|biorxiv|arxiv|github|gitlab|hornhautzwilling|Daniel|Böhringer|Boehringer|Freiburg|Frigelli|Annals|Biomedical Engineering|Whitford|Joda|Lohmüller|Nambiar|Handbuch|https?://|10\.1007/'
public=[]
for f in sorted(t.rglob('*')):
    assert not f.is_symlink()
    if not f.is_file():continue
    name=f.relative_to(t).as_posix()
    assert not re.search(banned,name+'\n'+f.read_text(),re.I),name
    assert f.suffix in {'.go','.toml','.py','.md','.sh','.mod','.inc',''}
    if name.startswith('environment/') or name in ['instruction.md','task.toml']:
        public.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+name)
config=tomllib.loads((t/'task.toml').read_text())
assert config['environment']==dict(cpus=2,memory_mb=4096,storage_mb=8192)
assert config['verifier']==dict(timeout_sec=600.0)
rules=(t/'tests/verify.py').read_text()
doc=(t/'environment/CONTRACT.md').read_text()
table=re.findall(r'^\| (Local|Membrane|Fast|Slow|EHZ|CIT) \| ([\d.]+) \| ([\d.]+) \|$',doc,re.M)
for i,key in enumerate(['LIMIT','CAP']):
    limit=ast.literal_eval(re.search('^'+key+r' = np.array\((.*)\)',rules,re.M)[1])
    assert limit==[float(row[i+1]) for row in table]
assert len(table)==6
(base/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

The public set contains the environment, instruction and task metadata. SHA-256 values below are relative to the task root. The environment has a single schema smoke and no answer data, archives or symlinks. The clean source snapshot in the image duplicates only this environment. A full tree text and filename scan plus review found zero paper attribution, institutional, repository, personal, host, shared-storage or mirror identifiers in the task contents. The assigned external task ID is unchanged. The source rights record and bibliographic caveat remain private.

The contract matches the six pooled and six per-regime limits in the verifier. The CPU-only image builds on the authorized base with Go installed at build time. The public smoke succeeded before and after the reference patch. No GPU, external fetch or training is needed during evaluation.

```text
'''+'\n'.join(public)+'\n```\n')
print('PASS',len(public),'public hashes')
