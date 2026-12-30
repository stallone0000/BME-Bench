from pathlib import Path
p=Path('solution/fit.py')
s=p.read_text()
s=s.replace('return centers, select(rate)/sd','return centers, select(rate)/sd, 1/data["sigma"]')
s=s.replace('def integrate(step, center, rate):','def integrate(step, center, rate, inv, drift, weights, dw):')
s=s.replace('    deriv = np.empty','    extra = np.zeros((g,d,2,c+1,5))\n    deriv = np.empty')
s=s.replace('                    shift = gain*step[l,j,i]','''                    shift = gain*step[l,j,i]+drift[l,p]*inv[l,p]
                    w = weights[l,i]''').replace('for b in range(c):','for b in range(c+1):').replace('z = center[l,0,p,b,i]-shift','z = center[l,0,p,b,i]-shift if b<c else 12.')
s=s.replace('(-.3989422804014327/n)*gain','(-.3989422804014327*w)')
s=s[:s.index('                        prob[l,j,p,b]')]+'''                        mass = (f-prev)*w
                        prob[l,j,p,b] += mass
                        deriv[l,j,p,b,i] = (v-old)*gain
                        extra[l,j,p,b,p] += (v-old)*inv[l,p]
                        for m in range(3):
                            extra[l,j,p,b,m+2] += mass*dw[l,i,m]
                        prev,old = f,v
    return prob,deriv,extra


def observe(step, basis, optics, drift):
    modes = basis[:,1:4]
    wt = np.exp(drift[:,2:] @ modes.T)
    wt /= wt.sum(1,keepdims=True)
    dw = modes[None]-(wt @ modes)[:,None]
    return integrate(step,*optics,drift,wt,dw)


def calibrate(ref, basis, optics, precision):
    """Starting calibration from untreated aliquots alone."""
    g = len(ref)
    drift = np.zeros((g,5))
    empty = np.zeros((g,1,len(basis)))
    for _ in range(6):
        p,_,j = observe(empty,basis,optics,drift)
        j = j.reshape(g,-1,5)
        residual = ref-p[:,0]*ref.sum(-1,keepdims=True)
        jt = (j/p.reshape(g,-1,1).clip(1.e-6)).transpose(0,2,1)
        h = jt @ (j*np.repeat(ref.sum(-1),ref.shape[-1],axis=1)[...,None])
        grad = (jt @ residual.reshape(g,-1,1))[...,0]-precision*drift
        drift += np.linalg.solve(h+np.diag(precision),grad[...,None])[...,0].clip(-.4,.4)
    return drift


'''+s[s.index('def kinetics'):]
s=s[:s.index('def likelihood')]+'''def likelihood(theta,basis,records,optics,soft):
    """Joint score of the event stream, with historical calibration in carry."""
    g = len(theta)
    pairs = g//2
    k = 4*basis.shape[1]
    params = theta[:,:k].reshape(g,4,-1)
    cost = info = score = old_p = old_j = 0.
    for t,(record,(step,partial)) in enumerate(zip(records,kinetics(params,basis,records))):
        _,_,_,mix,carry,decode,freq,total,ref = record
        sl = slice(k+5*t,k+5*t+5)
        raw,deriv,extra = observe(np.pad(step,((0,0),(0,1),(0,0))),basis,optics,theta[:,sl])
        # The reference lane has neither barcode contamination nor carry.
        bp = raw[:,-1].reshape(g,-1)
        bj = extra[:,-1].reshape(g,-1,5)
        bt = np.repeat(ref.sum(-1),ref.shape[-1],axis=1)
        bc = ref.reshape(g,-1)
        left = (bj/bp[...,None].clip(soft)).transpose(0,2,1)
        bh = left @ (bj*bt[...,None])
        bg = left @ (bc-bt*bp)[...,None]
        cost = cost - (bc*np.log(bp.clip(1e-18))).reshape(pairs,-1).sum(1)

        d,n = step.shape[1:]
        chain = partial[:,:,:,:,None]*basis
        kinetic_j = deriv[:,:d].reshape(g,d,-1,n) @ chain.transpose(0,1,3,2,4).reshape(g,d,n,k)
        fresh = (mix @ raw[:,:d].reshape(g,d,-1)).reshape(pairs,2,-1)
        j = np.zeros((g,fresh.shape[-1],theta.shape[1]))
        j[:,:,:k] = (mix @ kinetic_j.reshape(g,d,-1)).reshape(g,-1,k)
        j[:,:,sl] = (mix @ extra[:,:d].reshape(g,d,-1)).reshape(g,-1,5)
        j = j.reshape(pairs,2,fresh.shape[-1],-1)
        p = (1-carry)*fresh + carry*old_p
        deriv = (1-carry)*j + carry*old_j
        old_p,old_j = fresh,j
        prob = decode @ p
        jac = (decode[:,:,:,None,None]*deriv[:,None]).transpose(0,1,3,2,4)
        jac = jac.reshape(pairs,2*prob.shape[-1],-1)
        weight = total/np.maximum(prob,soft)
        cost = cost - np.sum(total*freq*np.log(prob.clip(1e-18)),axis=(1,2))
        jt = (jac*weight.reshape(pairs,-1,1)).transpose(0,2,1)
        info = info + jt @ jac
        score = score + jt @ (freq-prob).reshape(pairs,-1,1)
        for side in range(2):
            start = sl.start+side*theta.shape[1]
            block = slice(start,start+5)
            info[:,block,block] += bh[side::2]
            score[:,block] += bg[side::2]
    return cost,info,score


'''+s[s.index('class Transport'):]
s=s.replace('modes = min(7,n)','modes = min(6,n)').replace('        self.params =','        self.center = self.center.reshape(g,-1)\n        self.params =')
s=s.replace('[1.,.15,.085,.055,.035,.022,.013]','[1.,.19,.10,.056,.029,.015]').replace('[.21,.4,.25,.28]','[.17,.2,.13,.16]').replace('self.precision = np.tile(1/sd.ravel()**2,2)','''self.kinetic = 1/sd.ravel()**2
        self.instrument = np.array([.12,.11,.42,.28,.16])**-2''')
s=s.replace('decode,freq,total))','''decode,freq,total,data['reference']))
        init = calibrate(data['reference'],self.basis,self.optics,self.instrument)
        self.params = np.column_stack((self.params,init))
        self.center = np.column_stack((self.center,np.zeros_like(init)))
        self.precision = np.tile(np.r_[self.kinetic,np.tile(self.instrument,len(self.history))],2)''')
s=s.replace('[14,9,8,6,6]', '[10,7,6,5,5]').replace('step = next(kinetics(self.params,','step = next(kinetics(self.params[:,:len(self.kinetic)].reshape(g,4,-1),')
p.write_text(s)
