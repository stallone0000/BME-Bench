from pathlib import Path
from hashlib import sha256
import re,subprocess,sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
subprocess.run(['./check-recovery-r2'],cwd=a,check=True)
s=(a/'PUBLIC-HANDOFF.md').read_text()
hashes=re.findall(r'([a-f0-9]{64})  ([^\n]+)',s)
assert len(hashes)==16 and all(sha256((t/name).read_bytes()).hexdigest()==h for h,name in hashes)
assert not re.search('sawfish|github|https?://|/home/|/data/shared|mirror|shiqilong|hongyisen|spark-7873|btaf136|bioinformatics|10\\.1093|saunders|bme-227',s,re.I)
for tag in ['validation','validation-repeat']:
 tests=a/'r2-results'/tag/'tests'
 seed=int((a/'validation-r2.seed').read_text())
 for file in (t/'tests').iterdir():
  value=file.read_text().replace('806475193ULL); // scored',f'{seed}ULL);').replace('98765432101ULL',f'{seed+3}ULL')
  assert value==(tests/file.name).read_text()
assert 'scoring audit passed' in (a/'score-r2.log').read_text()
assert 'unpruned normalized joint L1' in (a/'audit-dp-r2.log').read_text()
code=(a/'report-r2.py').read_text().split('log=[]')[0]
exec(code)
for k in oracles+controls:
 print(k,read(k)['reward'],read(k)['counts']['pass'],failures(k),read(k)['timings']['scored_run_sec'])
print('headroom',min(h),max(h),'runtime',300/worst,600/gross)
