import cProfile,pstats,io
from phantom import *
from nets.decoder import CNNLSTMDecoder
from nets.ODE_solver import ECGParameterEstimator
p=cProfile.Profile()
for j in range(3):
    first=CNNLSTMDecoder().eval()
    second=ECGParameterEstimator().eval()
    for x,q,h,y in session(0,j):
        p.enable()
        second(first(x,q,h,12))
        p.disable()
pstats.Stats(p).strip_dirs().sort_stats('cumtime').print_stats(35)
