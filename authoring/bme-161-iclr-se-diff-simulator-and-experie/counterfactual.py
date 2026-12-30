"""Keep every capture unchanged and change only the final forcing."""
from workloads import generate_subject, REGIME_ORDER, x_to_eta
from utils.calibration import fit
from utils.plant import render
import numpy as np
import sys
import importlib.util
spec=importlib.util.spec_from_file_location('previous','/private/a-controls/r1_winner/utils/calibration.py')
previous=importlib.util.module_from_spec(spec)
previous.__package__='utils'
spec.loader.exec_module(previous)
for r in REGIME_ORDER:
    d=generate_subject(r,0)['visits'][0]
    data={k:d[k] for k in ('epoch','y','phase','u','center','width','load','sd','duration','stress','belt','bias','hp','dial','sigma','rho')}
    data.update(previous=None,memory=np.empty(0))
    changed=dict(data,stress=data['stress'].copy())
    changed['stress'][-1]*=-1
    new=d['terminal']-2*d['gain']*data['stress'][-1]*(1-np.exp(-data['duration'][-1]/d['tau']))
    def voltage(eta):
        return render(eta[:5],d['u_q'],d['phase_q'])
    delta=voltage(x_to_eta(d['rest']+d['load']@new,d['center'],d['width']))-d['V_true']
    old=voltage(previous.fit(changed))-voltage(previous.fit(data))
    prediction=voltage(fit(changed))-voltage(fit(data))
    assert not np.any(old)
    def rms(x):
        return round(1000*np.sqrt(np.mean(x*x)),3)
    print(r,'true change',rms(delta),'R1 change',rms(old),'R2 change',rms(prediction),'R2 contrast error',rms(delta-prediction))
