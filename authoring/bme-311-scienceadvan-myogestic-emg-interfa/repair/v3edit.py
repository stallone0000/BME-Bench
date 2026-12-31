from pathlib import Path
p=Path('filters.py')
s=p.read_text()
s=s.replace('self.positions = np.linspace(-2,2,33)','self.positions = np.linspace(-2,2,25)')
s=s[:s.index('        self.power =')] + '''        template = np.stack([m.transpose(0,2,1) @ m for m in
                             (b[:,self.digit==d] for d in range(4))],axis=1).reshape(len(b),4,-1)
        norm = np.linalg.norm(template,axis=2,keepdims=True)
        self.templates = template / np.maximum(norm,1e-12)
        self.norm = norm[:,:,0]
        self.overlap = self.templates @ self.templates.transpose(0,2,1)
        self.fit = np.linalg.inv(self.overlap+.01*np.eye(4))

''' + s[s.index('    def step'):]
s=s.replace('if total < 100*noise or self.level.max()<.06:', 'if total**2 > 11*np.sum(q*q):').replace('min(observed,noise*4)','min(observed,noise*4)')
s=s.replace('if mass>80*self.floor and np.sum(r*clean)<.035*mass:', 'if mass>120*self.floor and 0 < np.sum(r*clean)<.035*mass:').replace('1.-.14*np.clip(delta,-.12,.12)','1.-.06*np.clip(delta,-.12,.12)').replace('self.gain/self.gain.mean(),.70,1.5','(self.gain/self.gain.mean())**.986,.77,1.28')
s=s[:s.index('        response = self.match')] + '''        response = np.einsum("ij,j->i",self.match,clean.ravel())
        corr = np.einsum("ijk,k->ij",self.templates,clean.ravel())
        coef = np.maximum(0, np.einsum("ijk,ik->ij",self.fit,corr))
        residual = corr - np.einsum("ijk,ik->ij",self.overlap,coef)
        quality = np.sum(coef*(corr+residual),axis=1)/max(np.sum(clean*clean),self.floor**2)
        power = coef/self.norm
        amps = np.sqrt(power)
        penalty = np.sum((amps-self.level)**2,axis=1)
        score = quality*.42 + response/mass - .032*penalty/(.02+np.sum(self.level**2)+np.sum(power,axis=1))
        score -= .021*np.minimum(abs(self.positions-self.shift),1)
''' + s[s.index('        k = score.argmax()'):]
s=s.replace('if np.trace(clean)>12*self.floor:', 'if np.trace(clean)>24*self.floor and np.sum(self.resid[k]*clean)<.095*mass:').replace('.028*mass + 4*self.floor','.048*mass + 6*self.floor').replace('.55*uncertainty','.18*uncertainty').replace('1.035*self.level','1.033*self.level').replace('.28*np.clip(consistent','.20*np.clip(consistent').replace('.65*self.trend','.50*self.trend')
p.write_text(s)
