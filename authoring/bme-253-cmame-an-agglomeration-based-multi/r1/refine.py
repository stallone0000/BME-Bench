from pathlib import Path
s=Path('symmetric.py').read_text().replace('x,y,r,s,t=np.moveaxis(p[...,None],2,0)','x,y,r,s,t=np.moveaxis(p[:,:,:5,None],2,0)')
s=s.replace('        f=np.repeat(g,self.repeat,axis=0)', '''        # Local third-order modes capture asymmetric shoulders, without
        # assuming the direction of skew is the same for every contact.
        grad=g[:,:,None,:]*np.stack([u/r,w/s,u*v/r,w*z/s,u*w],axis=2)
        if p.shape[2]>5:
            d=(z-t*v)/np.sqrt(1-t*t)
            modes=np.stack([v**3-2*v,(v*v-.7)*d,(d*d-.7)*v,d**3-2*d],axis=2)
            extra=g[:,:,None,:]*modes
            g=np.maximum(0,g+(extra*p[:,:,5:,None]).sum(axis=2))
            grad=np.concatenate([grad,extra],axis=2)
        f=np.repeat(g,self.repeat,axis=0)''')
s=s.replace('        grad=g[:,:,None,:]*np.stack([u/r,w/s,u*v/r,w*z/s,u*w],axis=2)\n        jac=', '        jac=')
s=s.replace('k,m,R=self.k,5*self.k,self.repeat','k,m,R=self.k,p.shape[2]*self.k,self.repeat\n        extra=p.shape[2]-5')
s=s.replace('[0,0,.97,.97,0],k','[0,0,.97,.97,0]+[0]*extra,k').replace('[0,0,22,22,18],k','[0,0,22,22,18]+([2100,940,940,2100] if extra else []),k')
s=s.replace('for it in range(15):','''for it in range(20):
            if it==12:
                p=np.pad(p,((0,0),(0,0),(0,4)))''')
s=s.replace('            pred,J=self.camera', '''            if it>=10:
                # Project the variation of the reaction derivative within
                # each step onto cell means, retaining the full DG prediction.
                h=self.H[:self.n**2].T
                v1,v2,_=np.split(state,3,axis=1)
                def slope(v):
                    return -100*self.dt*(19.5*(3*v*v-2.026*v+.013)+40*self.dt)
                j1,j2,j3=np.split(jac,3,axis=2)
                correction=j1*slope(v1)[:,None]
                j2=j2/1.2+correction@h
                j3=j3/1.43+correction@(self.H[self.n**2:2*self.n**2].T/1.2)+(j2*slope(v2)[:,None])@h
                jac=np.concatenate([j1,j2,j3],axis=2)
            pred,J=self.camera''')
s=s.replace('[-.3,-.3,.54,.54,-.68],','[-.3,-.3,.54,.54,-.68]+[-.10]*(p.shape[2]-5),').replace('[self.n-.7,self.n-.7,1.9,1.9,.68])','[self.n-.7,self.n-.7,1.9,1.9,.68]+[.10]*(p.shape[2]-5))')
Path('fit.py').write_text(s)
