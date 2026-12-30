import cProfile,pstats
from signals import session
from nets.decoder import CNNLSTMDecoder
from nets.ODE_solver import ECGParameterEstimator
profile=cProfile.Profile()
for k in range(3):
    d=CNNLSTMDecoder()
    e=ECGParameterEstimator()
    for x,q,h,y in session(k):
        profile.enable()
        e(d(x,q,h,12))
        profile.disable()
pstats.Stats(profile).strip_dirs().sort_stats('time').print_stats(20)
