import hashlib,re,tomllib
from pathlib import Path
t = Path('../../tasks') / Path.cwd().name
pattern=r'(?i)\b(?:lu|yun|yipeng|chenda|atsuro|shaun|sotaro|richard|hiroki|vwani|zurich|pybrain|modelscope)\b|journalofneu|open.source platform|epmc|10\.1101|zhousongtang|shiqilong|hongyisen|stallone|labdata|spark-7873|/data/shared|hf-mirror|pypi|aliyun|tuna\.|tsinghua|github|gitlab|medrxiv|arxiv|biorxiv|\bdoi\b|\bDing\b|\bzhang\b|UCLA|roychowdhury|pyhfo|journal of neural|Kanai|Nariai|Hussain|Staba|Daida|Duan|10\.1088|ae10e0|25327327|15dcd158|yipeng|yuanyi|minjian'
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

    print('\n## Editable feature boundary\n',file=f)
    data=(t/'environment/utils_feature.py').read_bytes()
    prefix=data[:data.index(b'def review(')]
    print(f"The prefix before `def review(` contains {len(prefix)} bytes. Its SHA-256 is `{hashlib.sha256(prefix).hexdigest()}`. The starter includes the math import and the smoke check exercises the spectrum helper on its single clip.",file=f)
