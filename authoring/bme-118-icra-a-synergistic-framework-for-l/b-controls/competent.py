from pathlib import Path
src=Path('/controls/cosserat.inc').read_text().replace('self.z = np.zeros','self.m = np.zeros(9)\n            self.z = np.zeros').replace('q = .001*self.g*(.45*f.encoder+.55*self.z)','self.m=.86*self.m+.14*f.encoder\n        q = self.route(f.encoder,self.z,self.m)*.001').replace('+.45*np.linalg','+.19*np.linalg')
src+="""
    def route(self,e,z,m):
        u=self.g*(.45*e+.55*z)
        x=e-m
        u[...,1::3]-=.145*x[...,1::3]
        u[...,2::3]-=.145*x[...,2::3]
        u[...,4]+=.21*e[...,2]-.027*x[...,0]
        u[...,5]+=-.21*e[...,1]+.02*x[...,0]
        u[...,7]+=-.24*e[...,5]-.11*e[...,1]+.025*x[...,3]
        u[...,8]+=.24*e[...,4]-.11*e[...,2]-.028*x[...,3]
        return u
"""
node="""
    def advance(self,frame,body,drive):
        from .runtime import RATE
        from scipy.optimize import lsq_linear
        f,r=frame,self.robot
        y=np.r_[f.goals[0],f.axis,f.zones[0].ravel()]
        if not f.k:
            self.y=y
            self.T=self.D=np.zeros(2)
            self.prev=np.zeros(9)
        def gap(p,z):
            v=np.diff(p,axis=-2)
            a=z[:,None,:3]-p[...,None,:-1,:]
            v=v[...,None,:,:]
            t=np.clip((a*v).sum(-1)/(v*v).sum(-1),0,1)
            return np.linalg.norm(a-v*t[...,None],axis=-1).min(-1)-z[:,3]
        def heat(T,D,G):
            T=.82*T+.18*np.exp((8-np.maximum(G,0))/3)
            return T,D+(np.maximum(0,T-.55)/.45)**2
        if f.k:
            self.T,self.D=heat(self.T,self.D,gap(body,self.y[6:].reshape(2,4)))
        future=[y,2*y-self.y]
        self.y=y
        def cost(u):
            c,e,z,m=f.command,f.encoder,r.z,r.m
            T,D=self.T,self.D
            out=[]
            for step,target in zip(np.split(u,2,axis=1),future):
                c=c+step*RATE
                e=e+f.response*(c-e)
                z=np.clip(z,e-r.b,e+r.b)
                m=.86*m+.14*e
                p=r.sim.shape(.001*r.route(e,z,m))*1000
                v=p[:,30]-p[:,25]
                v/=np.linalg.norm(v,axis=1)[:,None]
                G=gap(p,target[6:].reshape(2,4))
                T,D=heat(T,D,G)
                out.extend([p[:,30]-target[:3],17*(v-target[3:6]),2*np.minimum(G-.035*D-6,0),
                            .5*np.minimum(G-9.4,0),.8*np.maximum(T-.7,0),3*np.maximum(abs(c)-LIMIT,0)])
            return np.hstack(out)
        low=np.maximum.reduce([-np.ones(9),drive/RATE-1.02,(-LIMIT-f.command)/RATE])
        high=np.minimum.reduce([np.ones(9),drive/RATE+1.02,(LIMIT-f.command)/RATE])
        bounds=np.r_[low,-np.ones(9)],np.r_[high,np.ones(9)]
        u=np.clip(np.tile(self.prev,2),*bounds)
        eye=np.eye(18)
        for _ in range(2):
            a=cost(u+np.vstack([np.zeros(18),eye*.001]))
            J=(a[1:]-a[0]).T/.001
            A=np.vstack([J,.55*eye,2.5*(eye-np.eye(18,k=-9))])
            b=np.r_[J@u-a[0],np.zeros(18),2.5*self.prev,np.zeros(9)]
            u=lsq_linear(A,b,bounds=bounds,method='bvls').x
        self.prev=u[:9]
        return self.prev*RATE-drive
"""
for name,key,code in [('cosserat','observe',src),('control_node','advance',node)]:
    p=Path('wbc/'+name+'.py')
    p.write_text(p.read_text().split('    def '+key+'(')[0]+code)
