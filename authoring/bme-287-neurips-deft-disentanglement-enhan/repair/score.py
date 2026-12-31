import sys, numpy as np, torch
sys.path[:0]=['/frozen','/solution']
from fixed_model import GaussianBranchDisentangler as D
from pathlib import Path
def eval_variant(src, idx):
    env={}
    exec(src,env)
    out=[]
    for k in idx:
        d=np.load('/results/fit/%d.npz'%k)
        env['estimate']=lambda z,v:(z.copy(),v.copy())
        obs=env['prepare'](d['z'],d['v'],(d['ez'],d['ev'],d['c'],d['s']))
        torch.manual_seed(0)
        model=D(6,num_transition_components=2,remove_gate_init=6).eval()
        ch,sh=(x.double().numpy() for x in model.decode(*(torch.Tensor(a) for a in obs)))
        c,s=d['C'].astype(float),d['S'].astype(float)
        error=ch-c
        def rec(c,s):
            return s[:,None]+np.exp(.5*s[:,None])*c
        a=error[:,3:14]
        stats=[error[c<-.35],sh-s,np.diff(error,axis=1),a[:,:,::3]-a[:,:,2::3],rec(ch,sh)-rec(c,s),a[abs(c[:,3:14])<.05]]
        out.append([(np.sum(x*x),x.size) for x in stats])
    out=np.array(out)
    def rms(x):
        return np.sqrt(x[...,0]/x[...,1])
    return np.vstack([rms(out.sum(0)),rms(out).reshape(-1,4,6).max(0)])
limits=np.array([[.1337,.0306,.0632,.0945,.0598,.0510],[.1295,.0334,.0636,.1003,.0637,.0546],[.1532,.0394,.0664,.1057,.0707,.0568],[.132,.0311,.0614,.0962,.0607,.0496],[.1693,.027,.0741,.1018,.0574,.0545]])
if __name__=='__main__':
    src=Path('/solution/estimator.py').read_text()
    for name,new in [('base',src),('soft',src.replace('.27+4.3','.12+3.6').replace('.32,1.8','.16,1.8').replace('.00055','.00025').replace('.22*content + .78','.12*content + .88')),('small',src.replace('    style = style.clip','    content *= 1-.45*np.exp(-(content/.108)**2)\n    style = style.clip')),('tilt',src.replace('.0012','.00025').replace('dist/2.2','dist/1.2')),('cov',src.replace('1.10*np.cov','.77*np.cov').replace('.27+4.3','.14+3.8').replace('.32,1.8','.22,1.8').replace('.00055','.0003'))]:
        score=eval_variant(new,range(8,12))
        print(name,'\n',np.round(100*(1-score/limits),1),flush=True)
