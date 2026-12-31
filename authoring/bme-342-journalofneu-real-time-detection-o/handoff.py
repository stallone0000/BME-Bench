from pathlib import Path
import hashlib, re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
public=[t/'instruction.md', t/'task.toml', *sorted((t/'environment').rglob('*'))]
patterns = r'shiqilong|zhousongtang|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|doi\b|10\.1088|ae0965|Journal of Neural|Angrick|Shiyu|Rabbani|Joshi|Candrea|Milsap|Gordon|Rosenblatt|Clawson|Maragakis|Tenore|Fifer|Ramsey|Crone|corticom|TICC|real-time detection of spoken|f9e470b9|iopscience|NCT03567213'
for f in t.rglob('*'):
    assert not f.is_symlink()
    if f.is_file():
        assert not re.search(patterns,f.read_text(),re.I),f
assert (t/'environment/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
with (a/'PUBLIC-HANDOFF.md').open('w') as o:
    print('''# Public handoff

SHA-256 relative to the task root. All public files are listed, including the empty package initializer. No additional public assets or archives.

The complete task tree passed the paper, author, venue, identifier, repository URL, local identity, path and mirror checks. No forbidden provenance or host identifiers were found. The unchanged MIT notice includes its required institutional copyright holder. It contains no named paper author, paper reference or source link. The evidence, references and control runs stay outside the task.

```text''',file=o)
    for p in public:
        if p.is_file(): print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(t),sep='  ',file=o)
    print('```',file=o)
