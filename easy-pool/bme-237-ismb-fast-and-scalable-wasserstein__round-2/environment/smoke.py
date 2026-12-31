"""Interface exercise only."""
import numpy as np
from panel.ot import Transport

rng = np.random.default_rng(9)
plate = dict(x=rng.uniform(2.,3.,(2,6,48)), dose=np.exp(np.linspace(-2,2,9)),
             mix=np.full((3,5),.2), edge=np.tile(np.arange(23.)*.2,(2,2,1)),
             reporter=np.ones((2,48))/np.sqrt(48), bias=np.zeros(2),
             reference=np.ones((2,2,24),dtype=np.int64), sigma=np.full((2,2),.3), counts=np.ones((2,3,2,24),dtype=np.int64))
for i,size in enumerate([48,1]):
    plate[f'layers.{i}.weight'] = rng.normal(size=(size,48))
    plate[f'layers.{i}.bias'] = np.zeros(size)
    plate[f'layers.{i}.alpha'] = np.array(1.)
plate.update(epoch=np.array(0), pulse=np.array(1.), retain=np.array(0.), dt=np.array(1.),
             fraction=np.array(1.), carry=np.array(0.), bleed=np.zeros(2))
model = Transport(plate)
step = model.fit_distance_function(plate)
assert step.shape == (2,9,6) and step.dtype == np.float64 and np.isfinite(step).all()
assert model.transport(step).shape == (2,9,6,48)
print('interface OK')
