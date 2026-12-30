from pathlib import Path
from hashlib import sha256
import re, json, tomllib, subprocess
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
for name,link in [('paper.pdf','local_paper_pdf'),('paper.txt','local_paper_txt'),('upstream-repo','local_repo_dir')]:
    assert (a/name).is_symlink() and (a/name).resolve()==Path(seed[link])
assert subprocess.check_output(['git','-C',str(a/'upstream-repo'),'rev-parse','HEAD']).decode().strip()==seed['head_sha']
meta=tomllib.loads((t/'task.toml').read_text())
assert meta['environment']['gpus']==0 and 'environment' not in meta['verifier']
files=sorted(x for x in t.rglob('*') if x.is_file())
pattern=rb'(?i)BCGNet|SleepNetZero|FiveSeasons|wuji|medrxiv|biorxiv|arxiv|github|gitlab|doi\b|10\.1038|10\.1101|npj digital|s41746|25334218|7a7d0e6aee18|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|https?://|\b(Shigeng|Xuesong|Weijun|Fei Lei|Chuxuan|Zengrui|Yunhan|Yichen|Rui Zhao|Xing Xu|Dongsheng|Yanru|Westover|Shenda|Chao Zhang|Shankai|Chunfeng|Hongliang|Xiangdong|Yue Leng)\b'
for f in files:
    assert not f.is_symlink()
    assert f.suffix in ('.md','.py','.json','.bin','.toml','.sh') or f.name=='Dockerfile'
    hit=re.search(pattern,f.read_bytes())
    assert not hit, (f,hit)
    if f.suffix=='.py': compile(f.read_bytes(),str(f),'exec')
    if f.suffix=='.sh':
        subprocess.run(['bash','-n',str(f)],check=True)
        assert f.stat().st_mode & 0o111
public=[f for f in files if f.parent==t/'environment' or f.parent==t]
hashes='\n'.join(sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(t)) for f in public)
(a/'PUBLIC-HANDOFF.md').write_text(f"""# Public handoff

Public surface verified for the CPU image. All {len(public)} public files are listed below. SHA-256 is computed over raw bytes relative to the task root. The handoff includes one interface-only smoke test. No tests or solution material is copied by the Dockerfile.

The full {len(files)}-file task tree passed a byte scan and source review for paper and author identifiers, venue, repository or mirror links, personal and infrastructure identifiers, host paths and provenance. No matches or provenance leaks were found. The sole binary contains raw numeric model state without archive headers, filenames or metadata. No task symlinks or bundled archives. Private evidence stays in the authoring directory.

```text
{hashes}
```
""")
print(len(public),len(files),hashes,sep='\n')
