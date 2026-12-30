import json,datetime,pathlib
a=pathlib.Path(__file__).parent
j=a.parents[1]/'synth/b-verify-jobs'
rows={}
for mode in ['oracle','nop','standalone','static','strong','native-nop']:
    if mode in ('oracle','native-nop'):
        job=j/(a.name+'-'+mode.split('-')[-1])
        f=next(job.glob('*/verifier/results.json'))
        task=json.loads((f.parents[1]/'result.json').read_text())
        dt=task['verifier']
        t1,t2=[datetime.datetime.fromisoformat(dt[key]) for key in ('started_at','finished_at')]
        assert not task['exception_info']
        print(mode,(t2-t1).total_seconds())
    else:
        f=a/'b-runs'/mode/'results.json'
    d=json.loads(f.read_text())
    cases=d['cases']
    print('|',mode,'|',f.with_name('reward.txt').read_text().strip(),'|',d['counts']['pass'],'|',d['counts']['fail'],'|',sum(c['pass'] for c in cases[1:13]),'|',sum(c['pass'] for c in cases[-6:]),'|',cases[13]['peak_bytes'],'|')
    if mode in ('oracle','strong'):
        rows[mode]=[list(c['scores'].values()) for c in cases[1:13]]
        rows[mode].append([c['score'] for c in cases[-6:]])
for i,key in enumerate('Short Archive Change System Missing Motion'.split()):
    for typ,limit in [('pool',[.0356,.0124,.0404,.015,.00963,.0201][i]),('max',[.0476,.0162,.0542,.0207,.01315,.02725][i])]:
        x,y=[v[-1][i] if typ=='pool' else max(t[i] for t in v[:-1]) for v in rows.values()]
        print(f'| {key} {typ} | {x:.12g} | {y:.12g} | {limit} | {100*(1-x/limit):.2f}% |')
print()
print('## Preserved Role A distribution')
print()
print('Both manual Docker runs scored 1.0. All 72 per-regime comparisons and all six pooled comparisons passed in each run. Full precision data are in b-reference-oracle.log and b-reference-strong.log.')
print()
print('| Axis | Oracle | Strong | Ceiling | Oracle margin |')
print('|---|---:|---:|---:|---:|')
for i,key in enumerate('Short Archive Change System Missing Motion'.split()):
    for typ,limit in [('pooled',[.0356,.0124,.0404,.015,.00963,.0201][i]),('worst',[.0476,.0162,.0542,.0207,.01315,.02725][i])]:
        x,y=[json.loads((a/f'b-reference-{m}.log').read_text().splitlines()[0])[typ][i] for m in ('oracle','strong')]
        print(f'| {key} {typ} | {x:.12g} | {y:.12g} | {limit} | {100*(1-x/limit):.2f}% |')
