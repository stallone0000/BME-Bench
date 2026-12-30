from pathlib import Path
import json,datetime
b=Path(__file__).resolve().parent
a=b.parents[1]
job=a.parents[1]/'synth/b-verify-jobs'
read=lambda path:json.loads(path.read_text())
data={}
matrix=['| Run | Reward | Passed | Failed | Total | Failed numerical limits | Confident reversals or ties | Peak RSS bytes |','|---|---:|---:|---:|---:|---:|---:|---:|']
for c in ('oracle','nop','standalone-bypass','malformed','static','strong','weighted'):
    if c in ('oracle','nop'):
        root=job/(a.name+'-'+c)
        p=next(root.glob('*/verifier'))
        trial=read(p.parent/'result.json')
        assert trial['exception_info'] is None and read(root/'result.json')['stats']['n_errored_trials']==0
        v=trial['verifier']
        start,end=[datetime.datetime.fromisoformat(v[k].replace('Z','+00:00')) for k in ['started_at','finished_at']]
        print(c,(end-start).total_seconds(),p.parent.name)
    else:
        p=b/'corrected'/c/'logs'
    results=read(p/'results.json')
    cases=results['cases']
    reward=(p/'reward.txt').read_text().strip()
    data[c]={(r['family'],r['name']):r for r in cases if 'limit' in r}
    nfail=sum(not r['pass'] for r in data[c].values())
    rev=sum(not r['pass'] for r in cases if 'M' in r)
    print(c,results['counts'],reward,nfail,rev,sum(abs(r.get('M',0))>=3 for r in cases))
    matrix.append('| '+c+' | '+reward+' | {pass} | {fail} | {total} | '.format(**results['counts'])+f'{nfail} | {rev} | {results["peak_bytes"]} |')
matrix+=['','## Numerical comparisons','','Headroom is 100 × (1 − oracle / ceiling). Values use unrounded scores.','',
         '| Session | Axis | Oracle | Weighted | Round 1 | Ceiling | Headroom % |','|---|---|---:|---:|---:|---:|---:|']
for key,r in data['oracle'].items():
    h=100*(1-r['value']/r['limit'])
    matrix.append('| '+' | '.join(map(str,[*key,r['value'],data['weighted'][key]['value'],data['strong'][key]['value'],r['limit'],round(h,3)]))+' |')
    if h<15 or key[0]=='pooled':print(matrix[-1])
(b/'tables.md').write_text('\n'.join(matrix)+'\n')
