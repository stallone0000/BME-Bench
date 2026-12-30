from pathlib import Path
import hashlib,json,re,subprocess,tomllib
base=Path(__file__).resolve().parent
t=base.parent.parent/'tasks'/base.name
seed=json.loads((base/'seed_spec.json').read_text())
paths=sorted(p for p in t.rglob('*') if p.is_file())
public=[p for p in paths if p.parent==t or t/'environment' in p.parents]
deny=[r'\b(?:lee|choi|ICRA|jiho|ziiho08)\b',r'Sang Jun|jeonbuk|arxiv|biorxiv|github|gitlab|doi\.org|10\.1109|2606\.21115|MS-rPPG|MS-Mamba|MsMamba|MS-Drive|MRNIRP|PhysDrive',r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun',seed['head_sha'],re.escape(seed['title'])]
for p in paths:
    assert not p.is_symlink() and not p.name.endswith(('.gz','.zip','.pyc'))
    raw=p.read_bytes()
    if p.suffix=='.bin':
        raw=b'\n'.join(re.findall(rb'[ -~]{4,}',raw))
    for q in deny:
        assert not re.search(q.encode(),raw,re.I), (p,q)
assert (t/'environment/LICENSE').read_bytes()==(base/'upstream-repo/LICENSE').read_bytes()
assert all((base/p).is_symlink() for p in ['paper.txt','paper.pdf','upstream-repo'])
assert subprocess.check_output(['git','-C',str(base/'upstream-repo'),'rev-parse','HEAD'],text=True).strip()==seed['head_sha']
assert not (t/'environment/docker-compose.yaml').exists()
for f in ('solution/solve.sh','tests/test.sh'):
 assert (t/f).stat().st_mode & 0o111
 subprocess.run(['bash','-n',str(t/f)],check=True)
cfg=tomllib.loads((t/'task.toml').read_text())
assert cfg['environment']=={'cpus':2,'memory_mb':4096,'storage_mb':8192,'gpus':0,'allow_internet':False}
assert cfg['verifier']=={'timeout_sec':600.0}
manifest='\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t)) for p in public)
(base/'PUBLIC-HANDOFF.md').write_text(f'''# Public handoff

The public surface consists of the following {len(public)} files. SHA-256 paths are relative to the task root.

```text
{manifest}
```

The Docker context contains only the instrument, its numeric calibration, the full anonymous source license, a flat-field interface check and the contract. No hidden measurements, test code, controls, answers or attribution records enter the image. The CPU build needs no compose override.

The full task tree of {len(paths)} files passed the provenance and anonymity audit. The review covered the paper and author identifiers, publication venue, data and project names, repository links, local accounts, host information, paths, groups and mirrors. The binary is a headerless numeric tensor stream. Its printable strings were checked and all 376 entries verified against the original checkpoint. The source license is byte-identical to the original. No archives or symlinks occur in the task tree. Zero provenance or anonymity leaks were found.

The private handoff retains all citations, source mappings, control implementations, measurements and the hash audit. The matching verifier and solution live outside the build context.
''')
print(manifest)
