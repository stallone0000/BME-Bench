from pathlib import Path
import hashlib, re, tomllib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
pub=sorted((t/'environment').rglob('*'))+[t/'instruction.md',t/'task.toml']
paths=[p for p in t.rglob('*') if p.is_file()]
assert not any(p.is_symlink() for p in paths)
common=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|scdiffusion|eperluo|nature communic|biorxiv|arxiv|s41467|doi\.org|dual.cross.attention|10\.1038|10\.1101|multi.modal diffusion model'
for p in paths:
    assert not re.search(common,p.read_text(),re.I),p
    if p in pub: assert not re.search('Erpai|Luo|Qiao|Liu|Hao|Minsheng|Lei Wei|Zhang|Xuegong|preprint',p.read_text(),re.I),p
    if p.suffix=='.py': compile(p.read_text(),str(p),'exec')
assert (t/'tests/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
lines=['# Public handoff','','The public set below is complete. SHA-256 values are over the file bytes with paths relative to the task root.','','No author, paper, venue, repository URL, model name, institutional path, account, hostname or mirror identifier found on public review. No archive, symlink, generated cache or hidden fixture is in the build context. The upstream MIT notice travels with the private verifier, outside the agent workspace.','','```']
for p in pub:
    assert p.is_file()
    lines.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t)))
(a/'PUBLIC-HANDOFF.md').write_text('\n'.join(lines+['```','']))
print(len(paths),len(pub))
