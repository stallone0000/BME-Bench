from pathlib import Path
a=Path(__file__).resolve().parent
src=(a/'pilots/two-blas.inc').read_text()
src=src.replace('        step[-3:,-3:] = np.eye(3)','        # Treat fast strain and later polarization as independent disturbances.')
src=src.replace('        self._cov = u.T@u','        self._cov = u.T@u\n        self._cov[-3:,-3:] += sd**2*np.eye(3)')
(a/'a-controls/strong_competent_baseline/inverse.inc').write_text(src)
# Packet-local MAP with a diffuse source boundary and a stationary approximation
# for motion. Retain pilot tracking but do not propagate neural or DC estimates.
src=(a/'pilots/two-blas.inc').read_text()
i=src.index('    def _advance(')
k=src.index('    def recover(',i)
src=src[:i]+src[k:]
src=src.replace('        base = self._system(dynamics)','''        # The two initial phases of each rhythm have similar amplitudes.
        rho = dynamics[0,:,0]/(1-dynamics[1,:,0])
        sd = np.array([11,7,7,7,12,8,8,8,30])
        corr = np.r_[rho,.99]
        self._cov[:18,:18] = np.diag(np.tile(sd**2,2))
        self._cov[9:18,:9] = self._cov[:9,9:18] = np.diag(corr*sd**2)
        self._cov[-3:,-3:] = np.eye(3)*90.
        base = self._system(dynamics)''')
src=src[:src.index('        self._advance(sol,root)')]+'''        return sol[18:198].reshape(20,9)[:,:8].T.copy()
'''
(a/'a-controls/decoupled_or_static/inverse.inc').write_text(src)
