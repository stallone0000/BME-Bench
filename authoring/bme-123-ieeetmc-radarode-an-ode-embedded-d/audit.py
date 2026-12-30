from pathlib import Path
import hashlib, re, json, tomllib
a=Path(__file__).resolve().parent
seed=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/seed['task_id']
files=sorted(x for x in t.rglob('*') if x.is_file())
for path in files:
    data=path.relative_to(t).as_posix()+'\n'+path.read_text()
    forbidden=r'(?i)radarode|\bIEEE\b|\bTMC\b|Transactions on Mobile|\bEMBC\b|mmecg|\bli\b|zhang|yuanyuan|lingxiao|runwei|\bguan\b|\byang\b|\byue\b|\blim\b|\bRui\b|\bYutao\b|\bdoi\b|10\.\d{4,9}/|arxiv|biorxiv|2408\.01672|github|gitlab|https?://|zyy0844|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|'+seed['head_sha']
    assert not re.search(forbidden,data),path
    assert not path.is_symlink()
    if path.suffix=='.py':
        compile(path.read_text(),str(path),'exec')
config=tomllib.loads((t/'task.toml').read_text())
assert config['environment']==dict(network_mode="no-network",cpus=2,memory_mb=4096,storage_mb=8192,gpus=0)
assert config['verifier']==dict(timeout_sec=1000.0)
assert config['agent']==dict(timeout_sec=3600.0)
assert config['metadata']==dict(author_name='BME-Bench',difficulty='hard',category='T08_BSWS')
visible=[x for x in files if x.parent==t or (t/'environment') in x.parents]
sums='\n'.join(hashlib.sha256(x.read_bytes()).hexdigest()+'  '+str(x.relative_to(t)) for x in visible)
(a/'PUBLIC-HANDOFF.md').write_text(f"""# Public handoff

The public set comprises the {len(visible)} files below. Paths are relative to the task root. This is the Round 2 switching, drift and dual-echo instrument. Checked every task file ({len(files)} total, all text) and relative filename. No provenance or anonymity leaks found in the task. Checks covered identifying paper terms, citation identifiers, authors, source locations and commit, users, host names, groups, internal paths, mirrors and web links. No archives or links in the task tree. The build context includes a single interface smoke fixture and excludes the solution, controls and scoring suite.

## SHA-256

```text
{sums}
```
""")
print(sums)
