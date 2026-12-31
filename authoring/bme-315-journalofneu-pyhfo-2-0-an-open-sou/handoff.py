import hashlib,re,tomllib
from caps import t
pattern=r'(?i)zhousongtang|shiqilong|hongyisen|stallone|labdata|spark-7873|/data/shared|hf-mirror|pypi|aliyun|tuna\.|tsinghua|github|gitlab|medrxiv|arxiv|biorxiv|\bdoi\b|\bDing\b|\bzhang\b|UCLA|roychowdhury|pyhfo|journal of neural|Kanai|Nariai|Hussain|Staba|Daida|Duan|10\.1088|ae10e0|25327327|15dcd158|yipeng|yuanyi|minjian'
files=sorted(p for p in t.rglob('*') if p.is_file())
for p in files:
    assert not p.is_symlink()
    hit=re.search(pattern,str(p.relative_to(t))+'\n'+p.read_text())
    assert hit is None,(p,hit.group())
conf=tomllib.loads((t/'task.toml').read_text())
assert conf['environment']['gpus']==0 and 'environment' not in conf['verifier']
with open('PUBLIC-HANDOFF.md','w') as f:
    print('# Public file inventory\n\nRelative paths from the task root. SHA-256 over the exact bytes. Inspected all',len(files),'task files, including private tests and solution, for publication identifiers, attribution, repository links, host identifiers, local paths and mirror names. Zero provenance or anonymity leaks found. All files are plain text. One synthetic interface smoke, no packaged data. Use is subject to the private license note in PROVENANCE.md.\n\n```text',file=f)
    for p in files:
        if p.parent==t or 'environment' in p.parts:
            print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(t),sep='  ',file=f)
    print('```',file=f)
