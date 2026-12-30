from pathlib import Path
import hashlib, re, tomllib, ast, os
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
files = sorted(f for f in t.rglob('*') if f.is_file())
public = [f for f in files if f.parent==t or 'environment' in f.parts]
banned = re.compile(r'Qinji|Yirui|Ke Yan|Dandan|Dashan|Dazhou|Zhanghexuan|Yanzhou|Yun Bian|Xiaowei|Yi Guo|Kuaile|Le Lu|Na Shen|Xianghua|Dakai|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|10\.1109|from slices? to sequence|IEEE|LN[-_]Tracker|\bTMI\b|3701886|2503\.07933|378d79e|\bdoi\b|medical imaging journal',re.I)
for f in files:
    s=f.read_text()
    assert not banned.search(str(f.relative_to(t))+' '+s), f
    assert not f.is_symlink()
    if f.suffix=='.py':
        ast.parse(s)
    if f in public:
        assert not re.search('831509|4817193|367162827|REGIMES|209401378',s)
for f in ['solution/solve.sh','tests/test.sh']:
    assert os.access(t/f,os.X_OK)
config=tomllib.loads((t/'task.toml').read_text())
assert config['environment']['gpus']==0 and 'environment' not in config['verifier']
manifest = '\n'.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(t)) for f in public)
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

The public surface consists of the following files. Paths are relative to the task root. SHA-256 covers the bytes on disk.

```text
'''+manifest+'''
```

The full task tree was scanned as UTF-8, including private solution and verifier files. No source title, personal authorship, publication or repository identifiers, internal path, account, host, group, or mirror strings were found. Anonymous corporate notices and the Apache license remain. The public files contain no hidden generator, suite seeds or calibration fixtures. No binary archives or symlinks are shipped. Only the environment directory enters the build context. CPU mode uses the authorized ARM64 base with no device reservation.
''')
print(len(files),'task files and',len(public),'public files')
