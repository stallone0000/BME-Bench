"""Private source and gate checks, run in the development image."""
from pathlib import Path
import ast, sys
sys.path[0:0] = ['/workspace','/tests']
import numpy as np
import selectivity as se, steering as st
import grade, phantom
from scipy.ndimage import gaussian_filter1d

# Execute just the pinned self-contained definitions, with no optional imports.
def source(path, names):
    tree = ast.parse(Path('/pinned',path).read_text())
    defs = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(defs) == len(names)
    env = dict(np=np,gaussian_filter1d=gaussian_filter1d,Iterable=list)
    exec(compile(ast.Module(body=defs,type_ignores=[]),path,'exec'),env)
    return env

taper = source('paper_figs/fig5_thresholds.py', ['_taper'])['_taper']
select = source('golgi/pipeline/selectivity.py', [
    'branch_ids_present','compute_branch_recruitment','_coalesce_offtarget_recruitment','compute_veraart_si'])
study, truth = phantom.phantom([3536,1],1,st,se)
bank,off,m,g,r,t,w,width = truth
ans=dict(mix=m,gain=g,rho=r,tau=t)
score=grade.grade(truth,ans,study['branch'],st,se)
assert (score==0).all()
for key in ans:
    for value in (np.nan,-1.,np.inf):
        a=ans[key].copy()
        a.flat[0]=value
        try:
            grade.grade(truth,dict(ans,**{key:a}),study['branch'],st,se)
        except ValueError:
            continue
        raise AssertionError('invalid physical model accepted')
for key in ['mix','gain']:
    try:
        grade.grade(truth,dict(ans,**{key:ans[key]*.98}),study['branch'],st,se)
    except ValueError:
        continue
    raise AssertionError('bad normalization')
drive=st.drives(bank,off,m,g,w)
th=se.thresholds(drive,width,r,t)
act,c,s=se.summarize(th,study['branch'],grade.AMPS)
assert np.array_equal(select['compute_veraart_si'](act,study['branch'],1),s)
for b,curve in select['compute_branch_recruitment'](act,study['branch']).items():
    assert np.array_equal(curve,c[b])
# Independent ordering: combine the potentials first, then process each waveform.
peaks=[]
for pos,ve in zip(study['xyz'].reshape(72,-1,3), study['ve'].reshape(72,-1,4,20)):
    arc=np.r_[0,np.linalg.norm(np.diff(pos,axis=0),axis=1).cumsum()]
    assert np.array_equal(taper(arc*1000),st._taper(arc*1000))
    v=np.einsum('nbc,eb,ec,eqc->neq',ve,m,g,w,optimize=True)
    v=gaussian_filter1d(v*taper(arc*1000)[:,None,None],1.2,axis=0,mode='nearest')
    d2=np.gradient(np.gradient(v,arc,axis=0),arc,axis=0)
    peaks.append(abs(d2[(arc>=arc[-1]*.2)&(arc<=arc[-1]*.8)]).max(0))
error=abs(np.stack(peaks,axis=1)-drive).max()
assert error<1.e-9
print('zero truth loss, 14 rejection checks, pinned taper and branch outputs exact')
print('independent potential-first peak max absolute difference',error)
