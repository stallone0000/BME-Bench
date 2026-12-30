"""Audit the numerical extraction and rejection of time/matrix mistakes."""
import ast, pathlib, sys, types
import numpy as np
from scipy import special
a = pathlib.Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
sys.path.insert(0,str(t/'environment'))
sys.path.append(str(t/'tests'))
import column
from phantom import build, sim_replay_exact, train, flux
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
d,th=build(7789,2)
truth=sim_replay_exact(d,th)
exec((t/'solution/inverse.py').read_text(),column.__dict__)
net=(t/'environment/network.py').read_text()+(t/'solution/connect.py').read_text()
exec(net)
xx=replay(d,th)
print('sparse vs dense replay',np.max(abs(xx-truth)))
assert np.allclose(xx,truth,atol=2e-7,rtol=2e-7)
logs,x,y,w=train(d,th)
wc,(xc,yc)=column._condition(d,th.reshape(-1,4).T,False)
for f,h in [(x,xc),(y,yc),(w,wc)]:
    np.testing.assert_allclose(f.ravel(),h,atol=1e-9,rtol=1e-9)
logs2=column._condition(d,th.reshape(-1,4).T[:,None,:],True)
np.testing.assert_allclose(logs,logs2.reshape(logs.shape),atol=1e-9,rtol=1e-9)
print('max conditioning log difference',np.max(abs(logs-logs2.reshape(logs.shape))))
X,Y,D=rng.dirichlet([1,1,1],size=10000).T
for j in range(300):
    e=rng.uniform(0.,400.,size=len(X))
    X,Y=flux(e,X,Y,530.,.52)
    D=1-X-Y
    assert np.all(np.minimum(np.minimum(X,Y),D)>=0)
print('simplex checks',300*len(X))
for label,variant,mutant in [
    ('one tick late',net,dict(d,lag=d['lag']+1)),
    ('transposed weights',net,dict(d,weight=d['weight'].swapaxes(-2,-1))),
    ('no tracts',net,dict(d,weight=d['weight']*0)),
    ('reset W',net.replace('.18*reset+.82*w.reshape(b,n)','reset'),d),
    ('reset resources',net.replace('x.reshape(b,n,1),y.reshape(b,n,1)','np.ones((b,n,1)),np.zeros((b,n,1))'),d),
    ('no depletion at emission',net.replace('state[0]*pools[0]','state[0]'),d)]:
    exec(variant)
    y=replay(mutant,th)
    bad=(np.abs(y-truth)>2.e-7*(1+abs(truth))).reshape(8,-1).any(1)
    print(label,bad.sum(),'of 8 inconsistent',np.max(abs(y-truth)))
    assert bad.all()
