from pathlib import Path
import os
s=Path('repair/v14.py').read_text()
s=s.replace('        k, power = self.register(clean)\n        mass', '        k, power = self.register(clean)\n        mass',1)
s=s.replace('self.confidence > 0.5 and self.common','self.confidence > 0.15 and self.common')
s=s.replace('self.confidence *= 0.94','self.confidence *= 0.975')
s=s.replace('        self.evidence = np.clip', '''        # Check the converse as well. The observed subspace should support
        # the calibrated fields of a proposed digit. This distinguishes
        # an untrained, coherent source from a rotation onto a neighbor.
        if mass > 24*self.floor:
            values, vectors = np.linalg.eigh(clean)
            ridge = .012*mass+2*self.floor
            weight = ridge / (np.maximum(values,0) + ridge)
            outside = (vectors * weight) @ vectors.T
            missing = np.einsum("ijk,k->ij", self.templates, outside.ravel())
            missing /= self.templates[:,:,::33].sum(2)
            fit -= .67 * (coef*missing).sum(1) / np.maximum(coef.sum(1), .15*mass)
        self.evidence = np.clip''')
(Path(os.environ['t'])/'solution/filters.py').write_text(s)
