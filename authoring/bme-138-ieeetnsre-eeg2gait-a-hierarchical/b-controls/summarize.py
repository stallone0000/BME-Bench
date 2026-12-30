from pathlib import Path
import json,datetime
base=Path(__file__).resolve().parent
id=base.parent.name
jobs=base.parents[2]/'synth/b-verify-jobs'
def load(path):
    return json.loads(path.read_text())
def data(name):
    if name in ('oracle','nop'):
        job=jobs/(id+'-'+name)
        folder=next(job.glob('*/verifier'))
        trial=load(folder.parent/'result.json')
        stamp=trial['verifier']
        dt=lambda k: datetime.datetime.fromisoformat(stamp[k].replace('Z','+00:00'))
        print(name, (dt('finished_at')-dt('started_at')).total_seconds(),trial['exception_info'],load(job/'result.json')['stats']['n_errored_trials'])
    else:
        folder=base/name/'log'
    r=load(folder/'results.json')
    print(name,r['counts'],(folder/'reward.txt').read_text().strip(),r['cases'][1:3])
    return r['cases']
if __name__=='__main__':
    for name in ['oracle','nop','strong-competent-baseline','standalone-bypass','static']:
        rows=data(name)
        for row in rows[-13:]:
            print(row['name'], *[round(v,6) for v in row['errors'].values()],row['pass'])
