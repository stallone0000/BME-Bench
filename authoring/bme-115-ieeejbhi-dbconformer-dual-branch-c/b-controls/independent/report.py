from pathlib import Path
import datetime,json
b=Path(__file__).resolve().parent
a=b.parents[1]
task=a.name
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(path):return json.loads(path.read_text())
def elapsed(item):
    return (datetime.datetime.fromisoformat(item['finished_at'])-datetime.datetime.fromisoformat(item['started_at'])).total_seconds()
trials={}
print('## Native Harbor 0.28.0 on Docker\n')
print('| Agent | Reward | Pass | Fail | Exceptions | Verifier seconds | Peak sampled RSS bytes |\n|---|---|---|---|---|---|---|')
for name in ['oracle','nop']:
    trial=next((jobs/(task+'-'+name)).glob('*/result.json'))
    r=read(trial)
    d=read(trial.parent/'verifier/results.json')
    trials[name]=d
    reward=(trial.parent/'verifier/reward.txt').read_text().strip()
    print('',name,reward,d['counts']['pass'],d['counts']['fail'],int(r['exception_info'] is not None),elapsed(r['verifier']),d['peak_bytes'],'',sep=' | ')
print('\n## Private controls\n')
print('| Control | Reward | Pass | Fail | Seconds | Failed continuous comparisons |\n|---|---|---|---|---|---|')
for name in ['nop','standalone-bypass','static','strong','weighted','malformed']:
    p=b/name/'logs'
    d=read(p/'results.json')
    print('',name,(p/'reward.txt').read_text().strip(),d['counts']['pass'],d['counts']['fail'],round(d['seconds'],4),sum('axis' in x and x['score'] is not None and not x['passed'] for x in d['cases']),'',sep=' | ')
    trials[name]=d
print('\n## All continuous comparisons\n')
print('Headroom uses 100 × (1 − oracle / ceiling). The last column flags each shortfall with the minimum ceiling required for 15% clearance, rounded upward to 12 decimal places. Scores use round-trip precision.\n')
print('| Session | Axis | Oracle | Weighted round 3 winner | Ceiling | Headroom % | Minimum if short |\n|---|---|---|---|---|---|---|')
import math
for x,y in zip(trials['oracle']['cases'],trials['weighted']['cases']):
    if 'axis' not in x:continue
    v=x['score']
    h=100*(1-v/x['limit'])
    print('',x['family'],x['axis'],v,y['score'],x['limit'],round(h,4),math.ceil(v/.85*1e12)/1e12 if h<15 else '','',sep=' | ')
