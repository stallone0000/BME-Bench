from pathlib import Path
import ast,bz2,zipfile,numpy as np
u=Path(__file__).parent/'upstream-repo'/'TVB'/'tvb_model_reference'
src=(u/'src/Zerlaut.py').read_text()
p=(u/'simulation_file/parameter/parameter_M_Berlin_new.py').read_text()
out='''"""Local cortical column. Public units are Hz, ms and pA."""
import numpy
from scipy import special as sp_spec

'''
for k in ['P_e','P_i']:
 out+=k+' = '+p.split("'"+k+"':")[1].split(']')[0]+']\n'
for d in ast.walk(ast.parse(src)):
 if isinstance(d,ast.FunctionDef) and d.name in ['get_fluct_regime_vars','threshold_func','estimate_firing_rate']:
  d.decorator_list=[]
  d.body=d.body[1:]
  out+='\n\n'+ast.unparse(d)+'\n'
out+='''
def TF(fe, fi, fe_ext, W, P, E_L, tau_e, tau_i):
    mu_V, sigma_V, T_V = get_fluct_regime_vars(
        fe, fi, fe_ext, 0., W, 1.5, tau_e, 0., 5., tau_i, -80.,
        10., 200., E_L, 10000, 0.05, 0.05, 0.2, 400, 0)
    V_thre = threshold_func(mu_V, sigma_V, T_V*10./200., *P)
    V_thre *= 1e3
    return estimate_firing_rate(mu_V, sigma_V, T_V, V_thre)


def advance(state, theta, drive):
    """Simultaneous 2.5 ms update. Each argument may contain broadcast arrays."""
    e, i, W_e = state
    tau_e, tau_i, b_e, tonic = theta
    E, I = e * .001, i * .001
    external = numpy.maximum(0., drive + tonic) * .001
    dE = (TF(E, I, external, W_e, P_e, -64., tau_e, tau_i) - E) / 20.
    dI = (TF(E, I, external, 0., P_i, -65., tau_e, tau_i) - I) / 20.
    dW = -W_e / 500. + b_e * E
    return e + 2500.*dE, i + 2500.*dI, W_e + 2.5*dW
'''
Path('environment/column.py').write_text(out)
with zipfile.ZipFile(u/'data/connectivity/connectivity_68.zip') as z:
 for name in ['weights','tract_lengths']:
  x=np.loadtxt(bz2.decompress(z.read(name+'.txt.bz2')).splitlines())
  np.savetxt('tests/'+name+'.txt',x,fmt='%.10g')
