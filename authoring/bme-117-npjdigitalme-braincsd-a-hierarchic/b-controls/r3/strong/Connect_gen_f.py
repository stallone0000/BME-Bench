import numpy as np
from torch import nn
from scipy.special import softmax

class generator(nn.Module):
    def estimate(self,scan,context):
        z=context
        h=scan['memory'][:,scan['network']]
        innov=(z-h*np.roll(z,1,axis=0))/np.sqrt(1-h*h)
        mate=scan['mate']
        library=scan['library']
        cov=[]
        for b in range(12):
            a=scan['gate'][b,scan['network']]
            w=np.sqrt(a)
            v=np.sqrt(1-a)
            first=library*w[:,None]*w
            second=library*v[:,None]*v
            # Match empirical second moments under both inverse rotations.
            cross=first.reshape(14,-1)@second.reshape(14,-1).T
            norm=(first**2).sum((1,2))[:,None]+(second**2).sum((1,2))+2*cross
            loss=[]
            obs=innov[b*5:b*5+5]
            c=scan['link'][b]
            d=np.sqrt(1-c*c)
            for coupling in [c,-c]:
                x=obs*d-obs[:,mate]*coupling
                empirical=x.T@x/5
                score=norm-2*((first*empirical).sum((1,2))[:,None]+(second*empirical).sum((1,2)))
                np.fill_diagonal(score,np.inf)
                loss.append(score)
            post=softmax(-.35*np.array(loss))
            total=0
            for coupling,mass in zip([c,-c],post):
                S=np.einsum('i,ijk->jk',mass.sum(1),first)+np.einsum('i,ijk->jk',mass.sum(0),second)
                tmp=d[:,None]*S+coupling[:,None]*S[mate]
                total+=tmp*d+tmp[:,mate]*coupling
            cov.append(total)
        return np.stack(cov)

    def forward(self,individual,scan,series,context):
        cov=self.estimate(scan,context)
        h=scan['memory'][:,scan['network']]
        # Propagate innovation covariance through event carry and temporal centering.
        basis=scan['basis']
        repeat=[]
        for profiles in [basis,*np.split(basis,5)]:
            profiles=profiles-profiles.mean(0)
            acc=0
            gram=0
            for j in reversed(range(len(h))):
                acc=profiles[:,j,None]+acc
                weighted=acc*np.sqrt(1-h[j]**2)
                gram+=cov[j//5]*(weighted.T@weighted)
                acc=acc*h[j]
            norm=np.sqrt(np.diag(gram))
            repeat.append(gram/norm/norm[:,None])
        repeat=np.stack(repeat)
        return .94*individual+.06*repeat,repeat
