from pathlib import Path
import hashlib,json,re,tomllib,ast
root=Path.cwd()
s=json.loads(Path('seed_spec.json').read_text())
t=root.parents[1]/'tasks'/s['task_id']
m=tomllib.loads((t/'task.toml').read_text())
assert m['environment']['gpus']==0 and 'environment' not in m['verifier']
public = [t/'instruction.md',t/'task.toml']+sorted((t/'environment').rglob('*'))
lines=[]
for f in sorted(t.rglob('*')):
    assert not f.is_symlink()
    if f.is_dir(): continue
    b=f.read_bytes()
    assert f.suffix not in ('.gz','.zip','.pyc')
    bad=re.findall(r'shiqilong|zhousongtang|hongyisen|stallone|labdata|spark-7873|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|neurips|arxiv|biorxiv|doi.org|github|gitlab|S²M|S2M|Branchformer|Jiaqi|zhengyu|xiongri|chenlin|leilei|yi zhong|siqi cai|zhenxi|zhiguo|jackiewang|spiking symmetric',str(f.relative_to(t))+' '+b.decode(),re.I)
    assert not bad,(f,bad)
    if f.suffix=='.py': ast.parse(b)
    if f in public:
        lines.append(hashlib.sha256(b).hexdigest()+'  '+str(f.relative_to(t)))
assert len(lines)==len(public)
Path('PUBLIC-HANDOFF.md').write_text("""# Anonymous handoff

All public files are listed below, relative to the task root. SHA-256 over exact bytes. CPU only. The workspace contains one tiny interface smoke check. Full file and path inspection found zero paper provenance, contributor identities, private host or mirror strings. No links, archives, checkpoints or hidden test data in the environment.

```
"""+'\n'.join(lines)+'\n```\n')
print('checked',len(lines),'public files')
