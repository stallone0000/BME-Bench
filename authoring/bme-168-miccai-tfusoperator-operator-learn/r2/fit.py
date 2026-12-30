from pathlib import Path
a=Path.cwd().parent
t=a.parents[1]/'tasks'/a.name
original=(a.parents[1]/'easy-pool'/(a.name+'__round-1')/'solution/inverse.py').read_text()
s=original.replace('class Tracker:', '''def thermal_step(case, temp, K, d, a):
    # Deposit the just-committed field. Use a simultaneous update on each face.
    amp = np.exp(case['hz'][:,None] * 1e-6 * (2j*np.pi*d + 2.5*a))
    p = np.abs((case['drive']*amp[:,None]) @ K.transpose(0,2,1))
    source = (case['dwell'].ravel() @ (p*p).reshape(-1,1728)).reshape(temp.shape)
    C = case['capacity']
    temp = temp + case['absorption'] * source / C
    for _ in range(3):
        delta = np.zeros_like(temp)
        for axis,weight in enumerate(case['conductance']):
            flow = np.diff(temp,axis=axis)*np.moveaxis(np.moveaxis(weight,axis,0)[:-1],0,axis)
            face = np.moveaxis(delta,axis,0)
            flux = np.moveaxis(flow,axis,0)
            face[:-1] += flux
            face[1:] -= flux
        temp += delta/C
    return temp * case['retain']


# Optical paths share an arbitrary piston. Work in differences from the last path.
DIFF = np.eye(8)[:-1] - np.eye(8)[-1]
OFFSETS = np.indices((3,)*7).reshape(7,-1).T.astype(float) - 1

def fuse(c,x,cov):
    # Resolve the lattice in the correlated posterior metric. All paths have
    # the same pitch. Compare lifts up to one cycle either side of each center.
    H = DIFF @ c['bridge']
    pitch = float(c['pitch'])
    v = DIFF @ c['fringe'] * (pitch/(2*np.pi)) - H@x
    v -= pitch*np.rint(v/pitch)
    S = H@cov@H.T + c['osd']**2 * (DIFF@DIFF.T)
    precision = np.linalg.inv(S)
    residuals = v + pitch*OFFSETS
    costs = np.einsum('ij,ij->i',residuals@precision,residuals)
    keep = costs < costs.min()+30.
    post = np.exp(-.5*(costs[keep]-costs.min()))
    post /= post.sum()
    gain = cov@H.T@precision
    mean = post@residuals[keep]
    centered = residuals[keep]-mean
    spread = centered.T@(post[:,None]*centered)
    return x + gain@mean, cov + gain@(spread-S)@gain.T


class Tracker:''')
s=s.replace('        self.base=np.r_[d,a]', '''        self.base=np.r_[d,a]
        self.temp=np.zeros((12,)*3)

    def commit(self,c,k,d,a):
        self.temp=thermal_step(c,self.temp,k,d,a)
        return d,a

    def reset_prior(self):''').replace('        self.temp=np.zeros((12,)*3)','        self.temp=np.zeros((12,)*3)\n        self.reset_prior()')
s=s.replace('        design=(h@F)[None]*t[:,None,None]+np.pad(h,((0,0),(0,8)))[None]*(1-t[:,None,None])','''        base=self.base+c['gain']@np.tanh(c['windows']@self.temp.ravel()/.55)
        old=np.eye(16,24)
        mix=np.column_stack((np.tile(t[:,None],(1,8)),np.tile(t[:,None]**2,(1,8))))
        design=h@(old+mix[:,:,None]*(F-old))''')
s=s.replace('phys=self.base+', 'phys=base+').replace('        current=self.base+h@self.state','''        self.state,self.cov=fuse(c,self.state,self.cov)
        self.cov=(self.cov+self.cov.T)*.5
        current=base+h@self.state''')
s=s.replace('        return current[:16],current[16:].clip(-1.5,.95)','        return self.commit(c,k,current[:16],current[16:].clip(-1.5,.95))')
(t/'solution/inverse.py').write_text(s)
