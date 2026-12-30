import re,hashlib,json,subprocess
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/"tasks"/a.name
assert subprocess.run(["sha256sum","--quiet","-c",str(a/'frozen-r2.sha256')],cwd=t).returncode==0
assert subprocess.run(["sha256sum","--quiet","-c",str(t/'tests/manifest.sha256')],cwd=t/'environment').returncode==0
graph=(t/'environment/src/graph.cpp').read_bytes()
upstream=(a/'upstream-repo/lib/spoa-rs/spoa-sys/spoa/src/graph.cpp').read_bytes()
assert graph.startswith(upstream+b'\n// BEGIN EXTENSION\n')
assert graph[:17626]==(a/'a-controls/r1_winner/src/graph.cpp').read_bytes()[:17626]
assert len([p for p in t.rglob('*') if p.is_file()])==24
for p in t.rglob('*'):
 assert not p.is_symlink()
 if p.is_file():
  assert not re.search('sawfish|github|https?://|/home/|/data/shared|mirror|shiqilong|hongyisen|spark-7873|btaf136|bioinformatics|10\\.1093|saunders|bme-227|arm64-dgx',p.read_text(),re.I),p
print('Upstream graph prefix, manifest, task digest, file types, public anonymity verified')
contract=(t/'environment/CONTRACT.md').read_text()
limits=[float(v) for v in re.findall(r'0\.\d{6}',contract.split('| Group |')[1])]
assert len(limits)==30 and limits==[float(v) for v in re.findall(r'0\.\d{6}',(t/'tests/verifier.cpp').read_text().split('LIMITS[5][6]')[1].split('};')[0])]
print('All 30 limits match the compiled evaluator source')
trial=json.loads((a/'HARBOR-SOL62M-R1.json').read_text())['attempts'][0]
def metrics(path):
 return {c['id']:c['details']['value'] for c in json.loads(path.read_text())['cases'] if 'value' in c['details']}
arch=metrics(Path(trial['trial_dir'])/'verifier/results.json')
assert len(arch)==20 and arch==metrics(a/'r2-results/recovery/results.json')
print('Recovered all 20 metrics from the winning trial exactly')
