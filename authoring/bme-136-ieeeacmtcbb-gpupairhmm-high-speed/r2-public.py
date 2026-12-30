from pathlib import Path
import hashlib,re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
public=[]
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if p.is_dir():continue
    assert p.is_file()
    data=p.read_bytes()
    name=p.relative_to(t).as_posix()
    s=data.decode('utf8')
    assert b'\0' not in data
    if name!='environment/LICENSE':
        for pattern in ['https?://','github','doi[.:]','arxiv','tcbb','zhousong','/data/','/home/','mirror','@','/mnt/','prefetched','harbor-jobs', 'schmidt','kallenborn','wichmann','chacon','hundt','a-controls','bme-136','bmebench-a-','upstream-repo']:
            assert not re.search(pattern,s,re.I), (name,pattern)
    if name.startswith('environment/') or name in ['instruction.md','task.toml']:
        public.append(hashlib.sha256(data).hexdigest()+'  '+name)
assert len(public)==14
assert (t/'environment/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff · Round 2

The task has one CUDA engine and three editable regions. The submission contract is in `environment/CONTRACT.md`. The public check covers compilation and the binary interface only. All public files are regular UTF-8 text, including the unmodified Apache 2.0 license. The package contains no source links, personal or infrastructure identifiers, hidden generator, or solution in the build context.

Verify the following SHA-256 digests relative to the task root.

```text
'''+'\n'.join(public)+'\n```\n')
print('public files',len(public))
