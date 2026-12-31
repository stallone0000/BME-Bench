#!/usr/bin/env bash
# Control 6: fullcov_uncoupled_rebound
# Near-oracle full joint Gaussian covariance over (Z, r, b), exact pilot tracking,
# resync detection, crossbar switching, fault rejection, and seam smoothing,
# EXCEPT it models current cable pickup m[j] and electrode rebound h[j] independently
# (marginal stationary variance on h[j], without cross-frame m[j] -> h[j+1] coupling).
python3 - <<'PY'
from pathlib import Path
src = Path("/solution/inverse.inc").read_text()
# Decouple h[j+1] from m[j] in _advance: set transition for h to 0 and marginal stationary variance
old = """        step[-3:,-6:-3] = .48*np.eye(3)
        step[-3:,-3:] = np.eye(3)
        self._mu = step@sol
        u = solve_triangular(root,step.T,trans='T',check_finite=False)
        self._cov = u.T@u
        self._cov[18:-3,18:-3].flat[::c+1] += .79**2
        self._cov[-3:,-3:] += .55**2*np.eye(3)"""
new = """        # Decoupled: treat next-frame rebound h as independent of current m[j] with marginal variance
        self._mu = step@sol
        u = solve_triangular(root,step.T,trans='T',check_finite=False)
        self._cov = u.T@u
        self._cov[18:-3,18:-3].flat[::c+1] += .79**2
        self._cov[-3:,-3:] += ((sd**2 + .55**2)/(1.0 - .48**2))*np.eye(3)"""
assert old in src, "expected block not found"
patched = src.replace(old, new)
p = Path("/workspace/spatial.py")
prefix = p.read_bytes().split(b"    # Extension point\n")[0]
p.write_bytes(prefix + patched.encode("utf-8"))
PY
