"""Audit the numerical extraction and rejection of time/matrix mistakes."""
import ast, pathlib, sys, types
import numpy as np
from scipy import special
a = pathlib.Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
sys.path.insert(0,str(t/'environment'))
sys.path.append(str(t/'tests'))
import column
from phantom import build, paired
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
d,th,truth=build(7789,1)
exec((t/'environment/network.py').read_text()+(t/'solution/connect.py').read_text())
x=replay(d,th)
print('grouped lag replay maximum difference',np.max(abs(x-truth)))
assert np.allclose(x,truth,atol=2e-7,rtol=2e-7)
for label,mutant in [('one tick late',dict(d,lag=d['lag']+1)),('transposed incoming weights',dict(d,weight=d['weight'].swapaxes(-2,-1))),('no tracts',dict(d,weight=d['weight']*0))]:
    y=replay(mutant,th)
    bad=(np.abs(y-truth)>2.e-7*(1+abs(truth))).reshape(12,-1).any(1)
    print(label,bad.sum(),'of 12 inconsistent')
    assert bad.all()
