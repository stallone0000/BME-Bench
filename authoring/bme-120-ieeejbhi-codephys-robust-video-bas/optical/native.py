from show import read,rows,Path,json
from datetime import datetime
import os
os.chdir(Path(__file__).resolve().parent)
s="""
## Harbor 0.28.0

Release trials used the local task path, shared main container and CPU execution. Native oracle case records match the Docker release exactly.

| Agent | Trial | Reward | Passed | Verifier seconds | Exceptions |
|---|---|---:|---:|---:|---:|
"""
for name in ('oracle','nop'):
 p=next(Path('jobs/release-'+name).glob('*/result.json'))
 d=json.loads(p.read_text())
 v=json.loads((p.parent/'verifier/results.json').read_text())
 reward=d['verifier_result']['rewards']['reward']
 assert reward==float(name=='oracle') and d['exception_info'] is None
 if name=='oracle':assert v['cases']==read('release/oracle_dev1.log')['cases']
 dt=lambda key:datetime.fromisoformat(d['verifier'][key])
 secs=(dt('finished_at')-dt('started_at')).total_seconds()
 assert secs<120
 s+=f"| {name} | {p.parent.name} | {reward} | {v['counts']['pass']}/36 | {secs:.4f} | 0 |\n"
Path('native.md').write_text(s)
