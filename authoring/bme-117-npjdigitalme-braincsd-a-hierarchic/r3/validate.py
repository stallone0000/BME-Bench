"""Cross-check the freeze, the isolated stress fixture and the raw calibration data."""
from pathlib import Path
import ast,hashlib,json
root=Path(__file__).resolve().parent
a=root.parent
t=a.parents[1]/'tasks'/a.name
f=root/'final'
seed=(f/'seed').read_text().strip()
for label in ['stress1','stress2']:
 for path in (t/'tests').iterdir():
  actual=(f/label/'suite'/path.name).read_text()
  assert actual==path.read_text().replace('0x971befb7',seed)
for line in (a/'r3-freeze.sha256').read_text().splitlines():
 h,path=line.split()
 assert hashlib.sha256((t/path).read_bytes()).hexdigest()==h
def read(label):
 return json.loads((root/label/'results.json').read_text())['cases']
def records(cases):return [c for c in cases if 'value' in c]
def scans(cases):return [c['errors'] for c in cases if 'errors' in c]
dev=read('final/dev1')
assert scans(dev)==scans(read('balanced/cal1'))
v=[records(read('balanced/cal%d'%k)) for k in (1,2,3)]
cal=[]
for j,c in enumerate(records(dev)):
 lim=sum(row[j]['value'] for row in v)/2.385
 assert round(lim,6)==c['limit']
 cal.extend([100*(1-row[j]['value']/c['limit']) for row in v])
print('Calibration range', min(cal),max(cal))
assert min(cal)>=15 and max(cal)<=24
print('Task manifest and both copies of the independent stress suite verified')
