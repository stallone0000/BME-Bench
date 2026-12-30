import json,datetime
from pathlib import Path
b=Path(__file__).resolve().parent
a=b.parent.parent
j=a.parents[1]/'synth/b-verify-jobs'
def load(n):
    if n in ['oracle','nop']:
        job=j/(a.name+'-'+n)
        f=next(job.glob('*/verifier/results.json'))
        trial=json.loads((f.parents[1]/'result.json').read_text())
        v=trial['verifier']
        seconds=(datetime.datetime.fromisoformat(v['finished_at'])-datetime.datetime.fromisoformat(v['started_at'])).total_seconds()
        print(n,seconds,trial.get('exception_info'),json.loads((job/'result.json').read_text())['stats']['n_errored_trials'])
    else:f=b/n/'results.json'
    r=json.loads(f.read_text())
    print(n,r['counts'],(f.parent/'reward.txt').read_text().strip(),r['cases'][0])
    print({k:v['fail'] for k,v in r['families'].items() if v['fail']})
    return r['cases']
if __name__=='__main__':
    import sys
    for n in sys.argv[1:]:
        r=load(n)
        print([x.get('value') for x in r[-5:]])
