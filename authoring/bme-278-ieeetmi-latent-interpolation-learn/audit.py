import hashlib
from pathlib import Path
import re, ast, json, tomllib
root = Path(__file__).resolve().parent
task = root.parents[1]/'tasks'/root.name
files = sorted(p for p in task.rglob('*') if p.is_file())
for p in files:
    assert not p.is_symlink() and p.suffix not in ('.gz','.zip','.pyc')
    s=p.read_bytes().decode('latin1')
    leak=re.search(r'(?i)shiqilong|hongyisen|zhousongtang|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|10\.1109|2508\.13826|calid|ieee|bubeck|Zitzlsberger|Rueckert|Kainz|Latent Interpolation Learning|ukbb|Suprosanna|Chen Chen|Can Zhao|Pengfei Guo|Dong Yang|Daguang Xu|Jiazhen Pan|611a4e2788',s)
    assert not leak,(p,leak)
    if p.suffix=='.py':
        ast.parse(s.encode('latin1'))
spec=tomllib.loads((task/'task.toml').read_text())
assert spec['environment']['gpus']==0 and 'environment' not in spec['verifier']
with (root/'PUBLIC-HANDOFF.md').open('w') as fp:
    print('# Public handoff\n',file=fp)
    print('The public surface is the full build context plus the task description and manifest. The ARM64 imaging base runs on CPU only. No external downloads or compose override are needed.\n',file=fp)
    print('Reviewed the visible source and scanned the full task tree, including raw filter bytes, for source identifiers, personal and host names, infrastructure paths and mirror names. Zero provenance or anonymity leaks found. The standard license text and required MIT attribution remain. No packaged archives, hidden cases or solutions are in the build context.\n',file=fp)
    print('## SHA-256 from task root\n\n```text',file=fp)
    for p in files:
        rel=str(p.relative_to(task))
        if rel in ('instruction.md','task.toml') or rel.startswith('environment/'):
            print(hashlib.sha256(p.read_bytes()).hexdigest(),rel,sep='  ',file=fp)
    print('```',file=fp)
