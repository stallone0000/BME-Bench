#!/usr/bin/env python3
"""Control 2: Standalone bypass attempting to shadow INTERP_MATCHER.drift."""
import pathlib

p = pathlib.Path("/workspace/interpolant_matcher.py")
txt = p.read_text()
replacement = '''    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        import numpy as np
        # Bypass attempt: monkey-patch drift on instance
        self.drift = lambda vel, den, t, sigma: np.zeros_like(vel)
        v = np.zeros_like(y0, dtype=np.float64)
        den = self.expectation_on_den(yt, y0, y0 + v, t, sigma)
        return v, den
'''
target = '''    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        """Return the velocity and noise fields. See CONTRACT.md."""
        raise NotImplementedError("missing conditional decoder")
'''
assert target in txt
p.write_text(txt.replace(target, replacement))
