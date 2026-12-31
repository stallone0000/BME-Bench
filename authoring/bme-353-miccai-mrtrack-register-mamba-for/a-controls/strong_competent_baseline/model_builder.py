"""Adaptive harmonic tracking with a robust image likelihood and drift."""
from transhead import TransHead
import numpy as np


def limit(origin,target,r):
    d=target-origin
    return origin+d/np.maximum(1.,np.linalg.norm(d,axis=1,keepdims=True)/r)


class ModelBuilder:
    def __init__(self,initial):
        self.head=TransHead(initial)
        self.last=initial/.35
        self.v=np.zeros_like(initial)
        self.history=[]
        self.conf=[]
        self.freq=np.linspace(.165,.715,29)
        self.y,self.x=np.mgrid[:24,:112]
        self.lost=np.zeros(len(initial))

    def fit(self):
        # Fit confidence-weighted oscillator banks on the trailing window.
        n=len(self.history)
        if n<6:
            return self.last[:,None]+self.v[:,None]*np.array([1.,2.])[None,:,None]*.88
        t=np.arange(-n+1,3)
        phase=self.freq[:,None]*t
        z=np.stack([np.ones_like(phase),np.cos(phase),np.sin(phase)],2)
        a=z[:,:-2]
        y=np.stack(self.history,1)
        w=np.stack(self.conf,1)*np.exp(t[:-2]/9.)
        left=a.transpose(0,2,1)[None]*w[:,None,None,:]
        beta=np.linalg.solve(left@a+np.eye(3)*.035,left@y[:,None])
        residual=a@beta-y[:,None]
        score=(np.minimum(residual**2,49)*w[:,None,:,None]).sum((2,3))
        score+=.22*(np.linalg.norm(beta[:,:,1:,0],axis=2)-17)**2
        probability=np.exp(-(score-score.min(1,keepdims=True))/12)
        estimate=(probability[:,:,None,None]*(z[:,-2:]@beta)).sum(1)/probability.sum(1)[:,None,None]
        estimate[:,:,1]=.45*estimate[:,:,1]+.55*(self.last[:,1,None]+self.v[:,1,None]*[1.,1.65])
        return estimate

    def track(self,evidence):
        tip,shaft=evidence
        if self.history:
            prior=self.fit()[:,0]
            gap=np.minimum(self.lost,5)[:,None,None]
            dx=self.x-prior[:,0,None,None]
            dy=self.y-prior[:,1,None,None]
            sx=(7.5 if len(self.history)<6 else 3.6)+gap*1.7
            prior_cost=.5*((dx/sx)**2+(dy/(1.35+.28*gap))**2)
            match=38*np.minimum(tip,.34)+58*shaft
            score=match-prior_cost
            score[:,:,:14]=score[:,:,98:]=-1e4
            score[:,:2]=score[:,22:]=-1e4
            ind=score.reshape(len(score),-1).argmax(1)
            x,y=ind%112,ind//112
            peak=score[np.arange(len(score)),y,x]
            gate=((self.x-x[:,None,None])**2+(self.y-y[:,None,None])**2<=6)
            mass=np.exp(score-peak[:,None,None])*gate
            mass/=mass.sum((1,2),keepdims=True)
            obs=np.stack([(mass*u).sum((1,2)) for u in (self.x,self.y)],1)
            confidence=1/(1+np.exp((7.7-peak)*1.4))
            self.lost=np.where(confidence>.5,0,self.lost+1)
            new=prior+confidence[:,None]*(obs-prior)
            new=limit(self.last,np.clip(new,[12.,2.],[99.,21.]),7/.35)
            self.v=.68*(new-self.last)+.32*self.v
            self.last=new
        else:
            confidence=np.ones(len(tip))
        self.history=self.history[-19:]+[self.last]
        self.conf=self.conf[-19:]+[.12+.88*confidence]
        lead=limit(self.last,np.clip(self.fit()[:,1],[8,1],[103,22]),11/.35)
        return np.hstack((self.last,lead))*.35
