"""First uncorrectable decision after truncating the two running filters."""
from workload import RecordingStream, REGIMES, PERIOD_PROFILES, score_epoch
from run_verifier import RECORDING_SEEDS
from instrument import Instrument
import numpy as np
import pilot, truncated
ref=Instrument(800)
full,short=Instrument(800),Instrument(800)
stream=RecordingStream(ref,REGIMES[0],PERIOD_PROFILES[0],RECORDING_SEEDS[0])
for i in range(5):
    e=stream.next_epoch()
    args=[e[k] for k in ('received','indices','side','sigma')]
    y=pilot.recover(full.patch_embed,*args)
    z=truncated.recover(short.patch_embed,*args)
    assert np.array_equal(y,z)==(i<3)
    def voltage(out):
        return 1e6*np.abs(out[0].astype('d')-e['X'][0])[e['mask']].mean()
    print('epoch',i,'identical',np.array_equal(y,z),'voltage_ppm full',voltage(y),'two innovations',voltage(z))
