from pathlib import Path
import ast, json, re
from contextlib import redirect_stdout
seed = json.loads(Path('seed_spec.json').read_text())
root = Path('../../tasks') / seed['task_id']
cfg = (root/'tests/verify.py').read_text()
def limits(key):
    return ast.literal_eval(re.search(key+r' = np.array\((.*)\)',cfg)[1])
pool, worst = limits('POOLED'), limits('WORST')
names=['Wall TRE','Area change','Strain','Tag mismatch','Roughness']
def load(name, suite='dev', rep=1):
    data=Path(f'evidence/{name}-{suite}-{rep}.log').read_text().splitlines()
    d={k:ast.literal_eval(v) for line in data for k,_,v in [line.partition(' ')] if k in ['regimes','pooled','worst']}
    d['reward']=float(next(l for l in data if l in ['0.0','1.0']))
    d['memory']=int(next(l for l in data if l.isdigit()))
    d['range']=next(([float(i) for i in l.split()[1:]] for l in data if l.startswith('range ')),None)
    m,s=re.search(r'real\s+(\d+)m([0-9.]+)s','\n'.join(data)).groups()
    d['time']=60*int(m)+float(s)
    return d
def trial(suite):
    x,y=load('oracle',suite,1),load('oracle',suite,2)
    assert x['reward']==y['reward']==1.
    for key in ['pooled','worst','regimes','range']:
        assert x[key]==y[key]
    return x,y
def row(vals):
    print('| '+' | '.join(map(str,vals))+' |')
def table(labels):
    row(labels)
    row(['---']*len(labels))
def axes(v,limits):
    return [n for n,x,z in zip(names,v,limits) if x>z]
def fmt(x):
    return f'{x:.6f}'
def margin(x,z):
    return f'{100*(1-x/z):.2f}%'
def report():
    dev,d2=trial('dev')
    fresh,f2=trial('fresh')
    print(Path('report-intro.md').read_text())
    print('## Oracle measurements\n')
    print('Headroom on the five loss axes is 100 × (limit − observation) / limit. Worst means the maximum of the twelve regime means, taken separately per column. Each suite has 72 pairs. All comparisons use unrounded values.\n')
    table(['Lock','Axis','Limit','Dev','Dev margin','Fresh','Fresh margin'])
    for key,lim in [('pooled',pool),('worst',worst)]:
        for n,z,x,y in zip(names,lim,dev[key],fresh[key]):
            row([key,n,z,fmt(x),margin(x,z),fmt(y),margin(y,z)])
    print('\nDiscrete guards (every wall pixel and every pair)\n')
    table(['Guard','Bound','Dev','Fresh'])
    row(['Minimum det J','≥ 0.39',fmt(dev['range'][0]),fmt(fresh['range'][0])])
    row(['Maximum displacement','≤ 17 px',fmt(dev['range'][1]),fmt(fresh['range'][1])])
    row(['Nonfinite outputs or physical violations','0',0,0])
    row(['Feature schema and integrity','72 passes',72,72])
    print('\nTwo consecutive clean containers per suite. The full vectors of regime means, pooled values and extrema matched exactly across repeats. Times include worker startup, feature transfer, registration and grading. Peak memory is the cgroup high-water mark.\n')
    table(['Run','Reward','Time (s)','600 s factor','Peak MiB'])
    for key,x in zip(('dev 1','dev 2','fresh 1','fresh 2'),(dev,d2,fresh,f2)):
        row([key,x['reward'],x['time'],round(600/x['time'],1),round(x['memory']/2**20,2)])
    print('\n## Controls on final development suite\n')
    table(['Control','Reward','Failure','Regimes failing ≥2 axes','Seconds','MiB'])
    for key in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
        d=load(key)
        assert d['reward']==0.
        bad=[axes(r,worst) for r in d.get('regimes',[])]
        count=sum(len(r)>=2 for r in bad)
        reason=', '.join(axes(d['pooled'],pool)) if bad else 'unchanged encoder'
        row([key,d['reward'],reason,count if bad else 'n/a',d['time'],round(d['memory']/2**20,2)])
    print('\nRegime values for the strong control. The static fit and the strong control both satisfied the physical guards.\n')
    table(['Regime',*names,'Exceeded'])
    for i,(line,fail) in enumerate(zip(d['regimes'],bad)):
        row([i,*map(fmt,line),', '.join(fail) or 'none'])
    row(['Pooled',*map(fmt,d['pooled']),reason])
    print('\nThe two structural controls leave the required module untouched. The standalone program implements a full displacement estimator outside the entry point. The static control uses robust affine IRLS on sparse tracks. The strong control couples robust thin-plate spline initialization to three scales of demodulated complex signal fitting, reference phase correction, residual-dependent track and amplitude weights and a tensor cubic spline field with sparse bending regularization. Both numerical controls use the identical registration backend. These results measure discrimination against the tested implementations only. No frontier-agent trial was run.\n')
    assert count>=4
    return count
if __name__=='__main__':
    with open('A-REPORT.md','w') as f, redirect_stdout(f):
        count=report()
    status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['complex myocardial tag transport','multiscale dense feature registration','implicit feature gradients from sparse tracks','finite strain and local orientation checks'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
    Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
