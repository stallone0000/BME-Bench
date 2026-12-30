import numpy as np
from .lmcore import TrajOptimizer as _T
class TrajOptimizer(_T):
    MODE = 'ramp'
    KW = dict(swept=False, obs_margin=0.25)
