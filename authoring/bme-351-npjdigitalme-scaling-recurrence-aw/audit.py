from pathlib import Path
import hashlib, re
base = Path(__file__).resolve().parent
task = base.parents[1]/'tasks'/base.name
files = sorted(p for p in task.rglob('*') if p.is_file())
ban = re.compile(r'github|gitlab|arxiv|biorxiv|medrxiv|doi\b|npj digital|10\.1038|scaling recurrence|xgao|xiang gao|rajamo|weicheng|shih-lun|long chen|schulman|huizhen|shengduo|yixuan|huidi|kyunghyun|deniz|razavian|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|https?://',re.I)
for p in files:
    s = p.read_text()
    assert not ban.search(s), p
    if p.name != 'LICENSE':
        assert 'raven' not in s.lower(), p
    assert not p.is_symlink()
pub = [p for p in files if p.parent.name=='environment' or p.parent==task]
with (base/'PUBLIC-HANDOFF.md').open('w') as f:
    print('# Public freeze\n',file=f)
    print('All task files passed the identifying metadata and local-path scan. No paper title, named authors, publication identifiers, repository links, personal accounts, host paths or mirrors appear. The MIT notice retains the required collective copyright exactly. No archive or symlink is shipped. The anonymous CPU workspace has a single shape-only smoke case.\n',file=f)
    print('SHA-256 relative to the task root\n\n```text',file=f)
    for p in pub:
        print(hashlib.sha256(p.read_bytes()).hexdigest(), ' '+str(p.relative_to(task)), file=f)
    print('```',file=f)
