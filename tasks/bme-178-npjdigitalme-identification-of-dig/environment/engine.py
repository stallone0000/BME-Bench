from pathlib import Path
import ctypes as ct
import numpy as np

ROOT = Path(__file__).resolve().parent
fields = (ROOT/'fields.txt').read_text().split()
lib = ct.CDLL(str(ROOT/'kernel.so'))
vector = np.ctypeslib.ndpointer(dtype='float64', flags='C_CONTIGUOUS')
lib.run.argtypes = [vector,vector,ct.c_int,vector,vector]

def simulate(p, init, n=96):
    q = np.array([p[k] for k in fields], dtype=float)
    x = np.empty((n,15))
    y = np.empty((n,16))
    stop = lib.run(q,np.ascontiguousarray(init,dtype=float),n,x,y)
    if stop != n:
        raise ValueError(f'failed at frame {stop}')
    return x,y

def phantom():
    p = dict(HR=72., tau_TS=.30,tau_TR=.15,
             C_SA=1.6,C_PA=4.,C_SV=48.,C_PV=8.,
             R_SA=1.,R_PA=.16,R_tSA=.08,R_tPA=.025,R_SV=.04,R_PV=.04,
             R_m_o=.016,R_m_c=4.,R_a_o=.009,R_a_c=65535.,
             R_t_o=.006,R_t_c=.95,R_p_o=.004,R_p_c=5000.,
             k_act_LV=58000.,k_act_RV=27000.,k_pas_LV=160000.,k_pas_RV=130000.,
             LAV0u=27.,RAV0u=27.,LAV0c=73.,RAV0c=70.,LAV1c=5.,RAV1c=5.,
             LEa=.60,REa=.60,LEp=.05,REp=.05,Pc=10.,K1=4.,expPeri=.4,Vh0=570.)
    x = np.array([-5.55,1.83,6.35,3.18,1.96,1.96,1.96,145.,165.,128.,384.,74.,112.,32.,32.])
    v = []
    for name, w, r in zip(('LV','SEP','RV'),(86,44,56),x):
        a = np.pi*(r*r+x[3]**2)
        z = 3*r*w*np.pi/a**2
        p['Vw_'+name] = float(w)
        p['Amref_'+name] = a*np.exp(-2*(z*z/12+.019*z**4))
        v.append(np.pi/6*r*(r*r+3*x[3]**2))
    x[7:9] = [v[1]-v[0]-65,v[2]-v[1]-50]
    return p,x

lib.calls.restype = ct.c_uint64
MODS = ('k_act_LV','k_act_RV','k_pas_LV','k_pas_RV','C_SA','C_PA',
        'R_SA','R_PA','R_m_c','R_t_c','K1')
CHANNELS = ('P_LV','P_RV','P_SA','P_PA','P_LA','P_RA','V_LV','V_RV',
            'QIN_LV','QOUT_LV','QIN_RV','QOUT_RV','sigma_LV','sigma_SEP',
            'sigma_RV','P_Peri')

def optParams(base,z):
    p = base.copy()
    for k, factor in zip(MODS, np.exp(z), strict=True):
        p[k] *= factor
    if p['K1'] >= 40 or p['k_act_LV'] > 10*p['k_act_RV'] or min(p.values()) <= 0:
        raise ValueError("inadmissible model")
    return p

def predict(case,z):
    p = optParams(case['base'],z)
    x,y = simulate(p,case['init'])
    for k,v in case['load'].items():
        p[k] *= v
    xx,yy = simulate(p,x[-1])
    return np.vstack((x,xx)), np.vstack((y,yy))
