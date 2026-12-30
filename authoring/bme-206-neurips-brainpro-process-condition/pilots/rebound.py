from pathlib import Path
p=Path('tests/grade.py')
s=p.read_text().replace('P = .78 * A[:, [4, 0, 5]] + rng.normal(0., .33, (C, 3))','P = .96 * A[:, [1, 5, 6]] + rng.normal(0., .015, (C, 3))')
s=s.replace('    slips = np.zeros((C, n_frames))','''    rebound = np.zeros(3)
    pickup = X.copy()
    pulse = np.r_[np.sin(np.pi*np.arange(18)/17)**2,0.,0.]''')
s=s.replace('        slips[:,j] = P @ kick','''        pickup[:,20*j:20*j+20] += (P@rebound)[:,None]*pulse
        rebound = .48*rebound + kick + rng.normal(0.,.55,3)''')
s=s.replace('U_ext[:, 2:] = X','U_ext[:, 2:] = pickup').replace('drive = X[:,sl] - fraction[prev,:,None]*X[route[prev],sl]', 'drive = pickup[:,sl] - fraction[prev,:,None]*pickup[route[prev],sl]').replace('+ slips[:,prev] + rng.normal','+ rng.normal')
p.write_text(s)
p=Path('solution/inverse.inc')
s=p.read_text().replace('np.zeros(c+18)','np.zeros(c+21)').replace('np.full(c,1024.)','np.full(c,1024.),np.full(3,1.e-8)').replace('198:198+c','198:201+c').replace('n = 201+','n = 204+')
s=s.replace('        self._last = None','''        pulse = np.r_[0.,0.,np.sin(np.pi*np.arange(18)/17)**2,0.,0.]
        self._pulse = np.stack([pulse[k:k+20] for k in (2,1,0)])
        self._last = None''')
s=s.replace('mat[198:-3,:198]', 'mat[198:-6,:198]').replace('        rhs = vec', '''        shape = tap@self._pulse
        pattern = self._polar[i]
        rebound = mat[-6:-3,:198].reshape(3,22,9)
        rhs = vec''')
s=s.replace('            rhs[idx] += y.T@wh','''            rebound[:,2-k:22-k] += (pattern.T@(shape[:,:,None]*wh[:,None,:]).reshape(len(i),-1)).reshape(3,20,9)
            rhs[idx] += y.T@wh
        mat[-6:-3,self._offset[i]] += pattern.T*(weight*gain*shape.sum(1))
        mat[-6:-3,-6:-3] += (pattern.T*(weight*(shape**2).sum(1)))@pattern
        mat[-3:,-6:-3] += (bridge.T*(weight*(shape@self._decay)))@pattern
        vec[-6:-3] += pattern.T@(weight*(y*shape).sum(1))''')
s=s.replace('step = np.zeros((18+c,len(sol)))','step = np.zeros((21+c,len(sol)))').replace('step[18:,18:198]','step[18:-3,18:198]').replace('step[18:,198:-3]', 'step[18:-3,198:-6]').replace('        step[18:,-3:] = polar','''        step[18:-3,-6:-3] = -rate[:,None]*self._polar*self._pulse[0].mean()
        step[-3:,-6:-3] = .48*np.eye(3)
        step[-3:,-3:] = np.eye(3)''').replace('self._cov[18:,18:].flat[::c+1] += .79**2','''self._cov[18:-3,18:-3].flat[::c+1] += .79**2
        self._cov[-3:,-3:] += .55**2*np.eye(3)''')
s=s.replace('        i = np.flatnonzero','''        polar = self.front_end[4]
        self._polar = polar-frac[:,None]*polar[neg]
        i = np.flatnonzero''').replace('        bad = np.mean','''        residual -= (self._polar[i]@sol[-6:-3])[:,None]*(tap@self._pulse)
        bad = np.mean''')
p.write_text(s)
