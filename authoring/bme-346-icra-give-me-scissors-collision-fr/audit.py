from pathlib import Path
import hashlib,re, json
a=Path(__file__).resolve().parent
root=a.parents[1]/'tasks'/a.name
public=[root/'instruction.md',root/'task.toml']+sorted(x for x in (root/'environment').rglob('*') if x.is_file())
seed=json.loads((a/'seed_spec.json').read_text())
pattern=r"zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|https?:|arxiv|biorxiv|2603\.02553|ICRA|IEEE|\bdoi\b|give.me.scissors|luo|shiquan|xuejin|junchen|ruizhi|runshi|zhang|wang|beihang|xuejinluo|"+re.escape(seed['head_sha'])
count=0
for f in root.rglob('*'):
    assert not f.is_symlink()
    if not f.is_file(): continue
    body=f.read_text()
    assert not re.search(pattern,str(f.relative_to(root))+'\n'+body,re.I),f
    count+=1
lines=['# Public handoff','',f'Checked {count} task files including verifier and solution. Clean UTF-8 source only. No symlinks, archives, paper identifiers, authors, source URLs, private paths, user or host identifiers or mirror addresses found in the file contents or relative names. The task directory identifier is assigned externally.','',f'SHA-256 for the {len(public)} public files, relative to the task root.','', '```']
for f in public:
    lines.append(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root)}')
(a/'PUBLIC-HANDOFF.md').write_text('\n'.join(lines+['```','']))
print(count,len(public))
