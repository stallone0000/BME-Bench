import re,hashlib,pathlib,tomllib
a=pathlib.Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
files=sorted(x for x in t.rglob('*') if x.is_file())
public=[x for x in files if x.parent==t or x.parent==t/'environment']
pat=r'(?i)(muss|neurips|arxiv|biorxiv|doi\b|github|gitlab|https?://|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|lotfollahi|kangjie|vahidi|liying|joseph clarke|baskar|rogerson|mengji|haniffa|kundaje|2611\.08086|599887a6|multi.scale and sequence.based|the authors|zheng|jin\b|clarke|vijaya|alphagenome|modelscope|sanger institute)'
for file in files:
    assert not file.is_symlink()
    m=re.search(pat,str(file.relative_to(t))+'\n'+file.read_text())
    assert not m,(file,m)
assert len(public)==8 and len(files)==11
assert tomllib.loads((t/'task.toml').read_text())['environment']['gpus']==0
s='# Public handoff for Round 1\n\nSHA-256 over file bytes. Paths are relative to the task root.\n\n```text\n'
for f in public:
    s+=hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(t))+'\n'
s+='''```

The agent sees the instruction and a CPU workspace built from the six environment files. One synthetic interface fixture is present. There is no compose override, network installation, archive, local path reference, training asset or hidden case in that workspace. Source and text inspection plus the pattern audit covered all 11 task files, including scoring and solution. Zero paper identifiers, author names, repository addresses, venue, personal or host identifiers, internal paths, or mirror URLs were found. The accompanying upstream copyright and permission notice remains in the private authoring record for distribution with source.
'''
(a/'PUBLIC-HANDOFF.md').write_text(s)
print(s)
