#!/bin/bash
set -eu
/solution/solve.sh
sed -i '/^    def estimate(/,$d' /workspace/electrophysiology_functions.py
cat >> /workspace/electrophysiology_functions.py <<'PY'
    def estimate(self):
        # Joint variable-projection Gauss-Newton in whitened coordinates.
        # Huber loss at 1.5 sigma, paired sparse IRLS, refit the four
        # strongest groups without shrinkage bias after support selection.
        x = np.zeros(self.k*2)
        active = np.arange(self.k)
        for it in range(28):
            idx = np.r_[active,active+self.k]
            H,g = self.normal(x,active,max(1.5,9*.60**it),False)
            scale = np.r_[np.where(active<5,4.,22.),np.where(active<5,3.,17.)]
            center = np.zeros_like(scale)
            reg = 1/scale**2
            if it < 18:
                size = np.linalg.norm((x[idx]/scale).reshape(2,-1),axis=0)
                group = np.where(active<5,1.,4./np.hypot(size,max(.01,.7**it)))
                reg *= np.tile(group,2)
            else:
                focal = np.tile(active>=5,2)
                center[focal] = scale[focal]*np.sign(x[idx][focal])
                reg[focal] /= .19**2
            H.flat[::len(H)+1] += reg
            x[idx] += np.linalg.solve(H,g-reg*(x[idx]-center))
            if it == 17:
                strength = np.linalg.norm((x/scale).reshape(2,-1),axis=0)
                active = np.r_[0:5,5+np.argsort(strength[5:])[-4:]]
                x.reshape(2,-1)[:,np.setdiff1d(np.arange(self.k),active)] = 0.
        return x
PY
