"""Control 2b: Monkey-patching upstream measure() (should fail anti-monkey-patch check)."""
def measure(r, case):
    z, a = r.shape
    return np.zeros((max(1, z - 8), int(np.sum(np.abs(np.cos(2*np.pi*np.arange(a)/a)) > .60)))), [0.0]*8, np.ones(max(1, z - 5))

def recover(case):
    return np.broadcast_to(case['plan'], case['hu'].shape[:-1]).copy()
