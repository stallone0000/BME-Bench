from pathlib import Path
import json,hashlib,re
here=Path(__file__).resolve().parent
a=here.parent
t=a.parents[1]/'tasks'/a.name
files=sorted(p for p in t.rglob('*') if p.is_file())
seed=json.loads((a/'seed_spec.json').read_text())
priv=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|10\.1109|2509\.13576|IEEE|CDPIR|Graeme|\bTMI\b|Haodong|Shuo Han|Haiyang Mao|Yu Shi|Changsheng|Jianjia|Weiwen|Hengyong|Cross-Distribution|https?://'
def digest(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t))
for p in files:
 assert not p.is_symlink()
 assert not re.search(priv.encode(),p.read_bytes(),re.I),p
 assert p.suffix not in {'.zip','.gz','.pyc'}
public=[p for p in files if p.parent==t or t/'environment' in p.parents]
assert len(public)==13 and not (t/'README.md').exists()
assert (t/'solution/solve.sh').stat().st_mode & 0o111
(a/'PUBLIC-HANDOFF.md').write_text('''# Paired CT public handoff

One CPU-only reconstruction task. The worker submits two modules. The controller runs the guided prior after every stage and commits the baseline before releasing contrast measurements. One public smoke fixture checks only interface shape and finiteness.

The binary-inclusive scan of the entire task found no source identifiers, personal names, private paths, host or group names, links or mirror strings. The public files below include all build inputs. SHA-256 paths are relative to the task root.

```text
'''+ '\n'.join(map(digest,public))+'\n```\n')
(here/'release.sha256').write_text('\n'.join(map(digest,files))+'\n')
print('clean',len(files),len(public))
