import hashlib, re, json, ast, tomllib
from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
pat=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|arxiv|biorxiv|doi\.org|10\.\d{4,9}/|github|gitlab|hiscanner|viscanner|nature communications|parklab|\b(Zhao|Luquette|Veit|Wang|Xi|Viswanadham|Shao|Walsh|Yang|Johnson|Park)\b'
pat+='|'+re.escape(seed['title'])+'|'+seed['head_sha']
for f in t.rglob('*'):
    assert not f.is_symlink()
    if f.is_file():
        assert f.suffix in {'.py','.md','.sh','.toml',''} and not re.search(pat,f.name+'\n'+f.read_text(),re.I),f
        if f.suffix=='.py': ast.parse(f.read_text())
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
public=[t/'instruction.md',t/'task.toml',*sorted(f for f in (t/'environment').rglob('*') if f.is_file())]
assert len(public)==8
lines=['# Blind public handoff','','The eight public files are listed relative to the task root. The full task tree passed a text scan for source identifiers, author and publication names, repository links, machine identifiers, personal paths and mirrors. No archives or symlinks are present. The workspace contains a single two-cell smoke fixture.','','```text']
for p in public:
    lines.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(t)}')
(a/'PUBLIC-HANDOFF.md').write_text('\n'.join(lines+['```','']))
print('Passed full tree scan and public manifest')
