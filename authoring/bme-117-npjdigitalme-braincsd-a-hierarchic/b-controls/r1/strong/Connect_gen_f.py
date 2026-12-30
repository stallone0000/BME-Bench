import numpy as np
from torch import nn
class generator(nn.Module):
    def forward(self,individual,scan,series,context):
        net=scan['network']
        lib=scan['library']
        z=context
        mem=scan['memory']
        h=mem[:,net]
        inn=(z-h*np.roll(z,1,axis=0))/np.sqrt(1-h*h)
        # Matched covariance filters for all ordered pair candidates.
        bank=np.repeat(np.eye(len(z))[None],6,axis=0)
        for l in range(1,len(z)):
            bank[:,l]*=np.sqrt(1-mem[l,:,None]**2)
            bank[:,l]+=mem[l,:,None]*bank[:,l-1]
        profiles=scan['basis']@bank
        cov=[]
        for j,gate in enumerate(scan['gate']):
            events=inn[scan['block']==j]
            S=events.T@events/len(events)
            a=gate[net]
            first=lib*np.sqrt(np.outer(a,a))
            second=lib*np.sqrt(np.outer(1-a,1-a))
            def flatten(m):
                return m.reshape(len(lib),-1)
            X,Y=flatten(first),flatten(second)
            score=(X@S.ravel()-.5*np.sum(X**2,1))[:,None]+(Y@S.ravel()-.5*np.sum(Y**2,1))[None,:]-X@Y.T
            np.fill_diagonal(score,-np.inf)
            i,k=np.unravel_index(score.argmax(),score.shape)
            cov.append(first[i]+second[k])
        out=[]
        for f in [profiles,*np.split(profiles,5,axis=1)]:
            F=f-f.mean(1,keepdims=True)
            total=np.zeros_like(lib[0])
            for j,g in enumerate(cov):
                A=F[:,:,scan['block']==j].reshape(6,-1)
                total+=g*(A@A.T)[net[:,None],net]
            scale=np.sqrt(total.diagonal())
            out.append(total/np.outer(scale,scale))
        return .99*individual+.01*np.eye(len(net)),np.stack(out)
