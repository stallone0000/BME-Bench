"""Audit the numerical extraction and rejection of time/matrix mistakes."""
import ast, pathlib, sys, types
import numpy as np
from scipy import special
a = pathlib.Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
sys.path.insert(0,str(t/'environment'))
sys.path.append(str(t/'tests'))
import column
from phantom import build_cohort, sim_replay_exact, sim_conditioning_exact, bind, _step_resource, check_pools
src = a/'upstream-repo/TVB/tvb_model_reference'
origin = ast.parse((src/'src/Zerlaut.py').read_text())
cls = next(x for x in origin.body if isinstance(x,ast.ClassDef) and x.name=='Zerlaut_adaptation_first_order')
methods = [m for m in cls.body if isinstance(m,ast.FunctionDef) and m.name in ('TF','threshold_func','get_fluct_regime_vars','estimate_firing_rate')]
for m in methods:
    m.decorator_list=[]
fn=dict(numpy=np,sp_spec=special)
exec(compile(ast.Module(body=methods,type_ignores=[]),'upstream','exec'),fn)
pt = ast.parse((src/'simulation_file/parameter/parameter_M_Berlin_new.py').read_text())
node=next(x for x in ast.walk(pt) if isinstance(x,ast.Assign) and getattr(x.targets[0],'attr','')=='parameter_model')
config={key.value:ast.literal_eval(v) for key,v in zip(node.value.keys,node.value.values) if not isinstance(v,(ast.BinOp,ast.Dict))}
ref = types.SimpleNamespace(**config,**{m.name:fn[m.name] for m in methods})
rng=np.random.default_rng(2211)
x,y,w,u=rng.uniform([0,0,0,-.5],[18,40,100,2.5],(4096,4)).T
ref.tau_e,ref.tau_i,b,v=rng.uniform([3.7,5,3,.2],[5.5,7.8,100,.6],(4096,4)).T
E,I=x*.001,y*.001
ext=np.maximum(u+v,0.)*.001
f=ref.TF(ref,E,I,ext,0.,w,ref.P_e,ref.E_L_e)
g=ref.TF(ref,E,I,ext,0.,0.,ref.P_i,ref.E_L_i)
original=np.stack((x+2500*(f-E)/20,y+2500*(g-I)/20,w+2.5*(b*E-w/500)))
clean=np.stack(column.advance((x,y,w),(ref.tau_e,ref.tau_i,b,v),u))
print('4096 x 3 component errors:',np.max(abs(clean-original),1))
np.testing.assert_allclose(original,clean,rtol=1e-13,atol=1e-13)
import zipfile,bz2
with zipfile.ZipFile(src/'data/connectivity/connectivity_68.zip') as z:
    for stem in ('weights','tract_lengths'):
        raw=np.loadtxt(bz2.decompress(z.read(stem+'.txt.bz2')).splitlines())
        cleaned=np.loadtxt(t/'tests'/(stem+'.txt'))
        print(stem,raw.shape,np.count_nonzero(raw),np.max(abs(raw-cleaned)))
        np.testing.assert_allclose(cleaned,raw,rtol=5e-10,atol=0)
d,th=build_cohort(177019,2)
truth=sim_replay_exact(d,th)
inv=(t/'solution/inverse.py').read_text()
exec(inv,column.__dict__)
net=(t/'environment/network.py').read_text()+(t/'solution/connect.py').read_text()
exec(net)
xx=replay(d,th)
print('sparse vs dense replay',np.max(abs(xx-truth)))
assert np.allclose(xx,truth,atol=2e-7,rtol=2e-7)
logs,x,y,depleted,w,c,h,tr=sim_conditioning_exact(d,th)
wc,(xc,yc,cc,hc,tc)=column._condition(d,th.reshape(-1,4).T,False)
logs2=column._condition(d,th.reshape(-1,4).T[:,None,:],True)
for label,ref,v in [('X',x,xc),('Y',y,yc),('W',w,wc),('C',c+0*x,cc),('H',h,hc),('T',tr,tc),('logs',logs,logs2)]:
    print(label,np.max(abs(ref.ravel()-v.ravel())))
    np.testing.assert_allclose(ref.ravel(),v.ravel(),atol=1e-9,rtol=1e-9)
# Random pulses and initial occupancies at the extremes of inventory.
x,y,d0=rng.dirichlet([1,1,1],size=10000).reshape(100,100,3).transpose(2,0,1)
dose=np.linspace(0,1,100)[:,None]
c=dose.copy()
h=np.zeros_like(x)
tr=np.zeros_like(x)
for j in range(300):
    e,i=rng.uniform(0.,400.,size=(2,100,100))
    x,y,d0=_step_resource(e,x,y,d0,530.,.52)
    c,h,new=bind(i,c,h,tr)
    assert (new>=tr).all()
    tr=new
    check_pools(x,y,d0,c,h,tr,dose)
print('conservation and monotone trapping checks',300*x.size)
for label,variant,mutant,model in [
    ('one tick late',net,dict(d,lag=d['lag']+1),inv),
    ('transposed tracts',net,dict(d,weight=d['weight'].swapaxes(-2,-1)),inv),
    ('no tracts',net,dict(d,weight=d['weight']*0),inv),
    ('reset W',net.replace('.18*reset+.82*w.reshape(b,n)','reset'),d,inv),
    ('reset resources',net.replace('    e,i,reset','    pools = (np.ones((b,n,1)),np.zeros((b,n,1)),*pools[2:])\n    e,i,reset'),d,inv),
    ('no depression at emission',net.replace('state[0]*pools[0]','state[0]'),d,inv),
    ('no ligand',net,dict(d,dose=0*d['dose']),inv),
    ('reverse boluses',net,dict(d,dose=d['dose'][:,::-1]),inv),
    ('no trapping',net,d,inv.replace('.991*b+delta,t+.009*b','b+delta,t+0*b')),
    ('separate local baths',net,d,inv.replace('c = c-delta.mean(axis=1,keepdims=True)','c = c-delta')),
    ('shared arms',net,d,inv.replace('delta.mean(axis=1,keepdims=True)','delta.mean(axis=(1,2),keepdims=True)')),
    ('frozen occupation at reconnection',net,d,inv.replace('c = c-delta.mean(axis=1,keepdims=True)','delta = .009*b').replace('t+.009*b','t+(.009*b if regions is not None else 0*b)'))]:
    exec(model,column.__dict__)
    exec(variant)
    out=replay(mutant,th)
    bad=(np.abs(out-truth)>2.e-7*(1+abs(truth))).reshape(8,-1).any(1)
    print(label,bad.sum(),'of 8 inconsistent',np.max(abs(out-truth)))
    assert bad.all()
