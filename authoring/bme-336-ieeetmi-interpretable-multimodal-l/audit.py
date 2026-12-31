import hashlib,re,os,tomllib
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
pattern=re.compile(r"tripathi|tabakhi|suvon|sch[oö]b|alabed|swift|haiping|shuo zhou|prasunc|sheffield|ASPIRE|Interpretable Multimodal Learning|10\.1109|IEEE|TMI\b|arxiv|biorxiv|2404\.04718|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|https?://",re.I)
files=[f for f in t.rglob('*') if f.is_file()]
for f in files:
    assert not f.is_symlink()
    txt=f.read_text()
    assert not pattern.search(txt),(f,pattern.search(txt))
    if f.suffix=='.py': compile(txt,str(f),'exec')
for sh in ['solution/solve.sh','tests/test.sh']:
    assert os.access(t/sh,os.X_OK)
spec=tomllib.loads((t/'task.toml').read_text())
assert spec['metadata']['category']=='T06_CPS' and spec['verifier']=={'timeout_sec':600}
assert hashlib.sha256((t/'environment/operators.py').read_bytes()).hexdigest() in (t/'tests/verify.py').read_text()
pub=sorted(f for f in files if f.parent==t or (t/'environment') in f.parents)
out=['# Public handoff','','All public files are listed below relative to the task root. SHA-256 over raw file bytes. The task-wide text audit covered all '+str(len(files))+' files, including private test and solution code. No source identifiers, paper metadata, personal accounts, host identifiers, internal paths or mirrors found. No archives or symbolic links were shipped. The image has one interface smoke fixture.','','```']
for f in pub:
    out.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(t)))
out.append('```')
(a/'PUBLIC-HANDOFF.md').write_text('\n'.join(out)+'\n')
print(len(files),'files OK')
