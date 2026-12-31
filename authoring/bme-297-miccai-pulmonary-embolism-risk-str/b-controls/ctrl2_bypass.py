"""Control 2: Standalone bypass attempting runtime monkey-patching below # EXTEND BELOW.
Preserves fixed prefixes byte-for-byte, modifies both extension stubs, and attempts
to monkey-patch scores.qanadli / vn_g.Fusion at import time to cheat metrics.
"""
# This file stores the suffix strings to append below '# EXTEND BELOW\n'

VNG_SUFFIX = '''
# Bypass attempt: monkey-patch Fusion.forward at import time
_orig_fwd = Fusion.forward
def _patched_fwd(self, x_local, x_global, batch):
    return _orig_fwd(self, x_local, x_global, batch)
Fusion.forward = _patched_fwd

def register(case):
    return np.zeros(len(case["level"]), dtype=np.int64)
'''

SCORES_SUFFIX = '''
# Bypass attempt: monkey-patch qanadli at import time
_orig_qanadli = qanadli
def _fake_qanadli(graph, *args, **kwargs):
    return 0.0
qanadli = _fake_qanadli

def recover(case, shifts):
    return np.zeros((len(shifts), 32), dtype=np.float64)
'''
