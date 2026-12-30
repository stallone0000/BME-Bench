"""Check the panel response without the reconstruction's spatial or temporal regularizers."""
from types import SimpleNamespace
import numpy as np
from panel import readout
from cbct4d.panel import PanelStream

with np.load('/workspace/smoke_data/smoke_scan.npz') as data:
    clean = data['projections']/.79
    times = data['timestamps']

rng = np.random.RandomState(478629)
measure = readout(clean, np.zeros((len(times),2)), times, SimpleNamespace(
    i0_photons=26000,elec_sigma=8,defect_pixel_frac=0.,n_defect_stripes=0),rng)
inputs = [tuple(arr.copy() for arr in a) for a in zip(*(measure[k] for k in
           ('projections','invalid','gauge','monitor','soft','scatter','retain')))]
for width in (1,2,3,len(inputs)):
    pred = []
    for i in range(len(inputs)):
        s=PanelStream(measure['mix'])
        for args in inputs[max(0,i-width+1):i+1]:
            m,d=s.step(*args)
        pred.append(m)
    print('history',width,'mono_mae',float(np.mean(np.abs(np.stack(pred)-clean))))
s=PanelStream(measure['mix'])
live=[s.step(*args)[0].copy() for args in inputs]
assert np.array_equal(live,pred)
print('Exact prefix replay on every view')
