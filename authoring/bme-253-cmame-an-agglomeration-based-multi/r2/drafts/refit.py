from pathlib import Path
a=Path(__file__).resolve().parent.parent
t=a.parents[1]/'tasks'/a.name
s=Path('calibration/first.sh').read_text()
s=s.replace('        self.n=n','        self.rx,self.ry=rx,ry\n        self.n=n',1)
s=s.replace('    def fit(self):\n        p,a,c=self.start()', '''    def fit(self,centers=None):
        if centers is None:
            p,a,c=self.start()
        else:
            p=np.pad(centers,((0,0),(0,0),(0,3)))
            p[:,:,2:4]=.95
            a=np.full((self.b,self.k),.43)
            c=np.zeros((self.b,17+self.k))
            c[:,7]=.245''')
s=s.replace('        return self.density(p,a)[0].T.copy()', '''        result=self.density(p,a)[0].T.copy()
        if centers is None and self.k>1:
            # A fit may split a broad contact and miss a small remote one.
            # Look for a missing peak in aligned residuals of these bursts.
            i,j=np.triu_indices(self.k,1)
            dist=np.linalg.norm(p[:,i,:2]-p[:,j,:2],axis=2)
            ids=np.flatnonzero(dist.min(1)<2.75)
            if ids.size:
                from scipy.ndimage import gaussian_filter,shift
                n=self.n
                shots=(4*ids[:,None]+np.arange(4)).ravel()
                points=p[ids,:,:2].copy()
                for l,g in enumerate(ids):
                    pair=dist[g].argmin()
                    keep,replace=i[pair],j[pair]
                    points[l,keep]=(points[l,keep]+points[l,replace])/2
                    residual=np.zeros((n,n))
                    for b in range(4*g,4*g+4):
                        gain=np.exp(self.plane@c[b,2:5])
                        for f in range(3):
                            d=c[b,:2]+(f-1)*c[b,5:7]
                            err=(self.good[b]*e[b]).reshape(3,-1)[f]
                            residual+=shift(np.clip(err/gain,-.1,.1).reshape(n,n),
                                            d[::-1],order=1,mode='nearest')
                    signal=gaussian_filter(residual,.84).ravel()
                    others=np.delete(points[l],replace,axis=0)
                    away=np.linalg.norm(self.xy[:,None]-others,axis=2).min(1)
                    signal[away<2.7]=-np.inf
                    points[l,replace]=self.xy[np.argmax(signal)]
                images=np.where(self.good,self.obs,np.nan)[shots].T.reshape(3,n*n,-1)
                sub=Burst(n,self.dt,self.rx,self.ry,self.blur,self.s,self.k,
                          self.u[:,shots],self.w[:,shots],images)
                result[:,shots]=sub.fit(points)
        return result''')
(t/'solution/solve.sh').write_text(s)
(a/'a-controls/standalone_bypass/solve.sh').write_text(s[:s.index('cat >/tmp')]+s[s.index('cat >estimate.py'):])
