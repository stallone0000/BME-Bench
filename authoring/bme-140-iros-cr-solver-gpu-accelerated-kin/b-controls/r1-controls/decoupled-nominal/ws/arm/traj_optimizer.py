from .lmcore import TrajOptimizer as _T
class TrajOptimizer(_T):
    MODE = 'ramp'
    KW = dict(scen=(1,), obs_margin=0.25)
