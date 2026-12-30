from workload import *
from run_verifier import RECORDING_SEEDS
from instrument import Instrument
import sys, time, importlib
torch.set_num_threads(1)
dev=Instrument(800)
r=int(sys.argv[2])
stream=RecordingStream(dev,REGIMES[r],PERIOD_PROFILES[r],RECORDING_SEEDS[r])
func=importlib.import_module(sys.argv[1]).recover
import cProfile, pstats
pr=cProfile.Profile()
for i in range(int(sys.argv[3])):
 e=stream.next_epoch()
 t=time.monotonic()
 pr.enable()
 y=func(dev.patch_embed,*[e[k] for k in ('received','indices','side','sigma')])
 pr.disable()
 print(i,round(time.monotonic()-t,3),np.round(np.array(list(score_epoch(dev,e['X'],y,e['mask']).values()))*1e6,2),np.max(abs(e['X']-y)),np.max(abs(dev.patch_embed._drive.ravel()-stream.drive.ravel())))
pstats.Stats(pr).sort_stats('tottime').print_stats(12)
