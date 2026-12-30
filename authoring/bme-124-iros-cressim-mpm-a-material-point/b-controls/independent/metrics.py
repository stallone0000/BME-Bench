from pathlib import Path
import json,datetime
base=Path('../../../../synth/b-verify-jobs')
task=Path.cwd().parents[1].name
def load(f):
    return json.loads(Path(f).read_text())
def values(d,axis):
    return [c for c in d['cases'] if c['family']==axis]
def native(name):
    job=base/(task+'-'+name)
    trial=next(job.glob('*/result.json'))
    j=load(trial)
    time=j['verifier']
    delta=(datetime.datetime.fromisoformat(time['finished_at'])-datetime.datetime.fromisoformat(time['started_at'])).total_seconds()
    d=load(trial.parent/'verifier/results.json')
    print('| Harbor',name,'|',d['counts']['pass'],'|',d['counts']['fail'],'|',j['verifier_result']['rewards']['reward'],'|',delta,'|',load(job/'result.json')['stats']['n_errored_trials'],'|')
    assert j['exception_info']==None and j['reward_valid']
    return d
print('| Run | Passed | Failed | Reward | Verifier seconds | Exceptions |\n|---|---:|---:|---:|---:|---:|')
o=native('oracle')
native('nop')
print('\n| Control | Passed | Failed | Reward | Seconds | Peak MiB | Pooled passes |\n|---|---:|---:|---:|---:|---:|---:|')
controls={}
for n in ['nop','bypass','static','symmetric','archived','strong']:
    d=controls[n]=load(n+'.json')
    log=Path(n+'.log').read_text().strip().splitlines()
    print('|',n,'|',d['counts']['pass'],'|',d['counts']['fail'],'|',log[-2],'|',round(d['seconds'],3),'|',round(int(log[-1])/1048576,2),'|',d['families']['pooled']['pass'],'|')
print('\n| Gate | Axis | Ceiling | Oracle | Margin | Symmetric | Archived | Strong |\n|---|---|---:|---:|---:|---:|---:|---:|')
for gate in ['Mean','Maximum']:
    for j,c in enumerate(values(o,'pooled')):
        a=c['name']
        def get(d):
            return values(d,'pooled')[j] if gate=='Mean' else max(values(d,a),key=lambda x:x['value'])
        lim=get(o)['limit']
        vs=[get(d)['value'] for d in [o,controls['symmetric'],controls['archived'],controls['strong']]]
        print('|',gate,'|',a,'|',lim,'|',vs[0],'|',f'{100*(1-vs[0]/lim):.4f}%','|',' | '.join(map(str,vs[1:])),'|')
print('\n| Axis | Oracle passes | Symmetric passes | Archived passes | Strong passes |\n|---|---:|---:|---:|---:|')
for c in values(o,'pooled'):
    a=c['name']
    print('|',a,'|',' | '.join(str(d['families'][a]['pass']) for d in [o,controls['symmetric'],controls['archived'],controls['strong']]),'|')
print('\nMaximum normalized midpoint discrepancy',max(c.get('nominal_ratio',0) for c in o['cases']))
print('\nRecovered replay determinant extrema',min(c['J'][0] for c in values(o,'fit_replay')),max(c['J'][1] for c in values(o,'fit_replay')))
print('\nLongest oracle fit plus transfer in seconds',max(c['seconds'] for c in values(o,'fit_replay')))
