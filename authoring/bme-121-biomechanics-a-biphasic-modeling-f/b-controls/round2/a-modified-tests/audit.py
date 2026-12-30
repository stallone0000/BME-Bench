import numpy as np
from math import pi, sqrt, exp

G=np.array([[.0089,.0193,.0295],[.0193,.9925,.0749],[.0295,.0749,.418]])
t=(1+np.array([-1,1])/sqrt(3))/2
N=np.array([1-t,t])

def require(ok,label):
    if not ok:
        raise ValueError(label)

def inspect(case,m,P,x):
    n=case['n']
    require(x.shape==(n+5,) and np.isfinite(x).all(),'state')
    u=x[:n+1]
    q,a,b,mid=x[-4:]
    r=np.linspace(a,b,n+1)
    R=r-u
    require(0<a<b and q<0 and np.all(np.diff(R)>0),'orientation')
    require(max(abs(R[0]-case['a0']),abs(R[-1]-case['b0']))<=1e-8,'endpoints')
    C,K,beta,gamma,s,f,k0,mode=m
    h=(b-a)/n
    def gp(y):
        return np.column_stack((y[:-1],y[1:]))@N
    hoop=np.linspace(1-s/2,1+s/2,n+1)
    radial=1/hoop if mode else np.ones_like(hoop)
    y=gp(r)
    lr=h/np.diff(R)[:,None]
    lt=y/gp(R)
    phi=1-(1-f)/(lr*lt)
    lam=np.stack(((gp(radial)@N)*lr,(gp(hoop)@N)*lt,np.ones_like(y)),axis=2)
    J=lam.prod(axis=2)
    require(np.all((J>0)&(phi>0)&(phi<1)),'porosity')
    S=lam**2/J[:,:,None]**(2/3)
    E=(S-1)/2
    v=S*(E@G)
    d=J-1
    l=np.maximum(d,0)+1e-12
    W=np.where(d>0,(beta*gamma*l**(gamma-1)+d)*np.exp(beta*l**gamma+d*d/2),(J-1/J)/2)
    stress=(C/J*np.exp((E*(E@G)).sum(2)))[:,:,None]*(v-v.mean(2,keepdims=True))+K*W[:,:,None]
    k=.001*k0*(lr*lt)**2*(phi/f)**3
    drop=-q*h*(1/(k*y)).mean(1)
    p=drop[::-1].cumsum()[::-1]
    require(np.all(drop>0) and abs(p[0]-P)<=1e-7 and abs(p[n//2]/P-mid)<=1e-7,'pressure')
    force=h/2*((stress[:,:,1]+q/k)@N.T)+(stress[:,:,0]*y).mean(1)[:,None]*[-1,1]
    require(np.max(abs(np.r_[force[:,0],0]+np.r_[0,force[:,1]]))<=1e-7,'nodal force')
    A=pi*(case['b0']**2-case['a0']**2)
    require(abs(pi*h*(y*(1-phi)).sum()/(A*(1-f))-1)<=1e-6,'solid')
    w=np.interp(sqrt((case['a0']**2+case['b0']**2)/2),R,r)
    V=pi*np.array([w*w-a*a,b*b-w*w])-A*(1-f)/2
    require(min(V)>0,'volumes')
    return V,p[1:],stress.mean(1)[:,:2]

def history(case,m,solve,assay=False):
    H=.12*pi*(case['b0']**2-case['a0']**2)
    B=np.zeros(2)
    M=np.zeros(2)
    net=0.
    rows=[]
    for P,D,g in case['pulses' if assay else 'protocol']:
        z=B.mean()/H
        a8=np.array(m[:8],float)
        a8[[0,1,6]]*=[1+.55*z,1+.9*z,exp(-m[10]*z)]
        a8[4]+=.06*(B[0]-B[1])/H
        x=solve(case,a8,P)
        V,p,s=inspect(case,a8,P,x)
        q,a,b=x[-4:-1]
        Q=-2*pi*q
        F=D*Q
        net+=g*F
        for i in range(2):
            L=M[i]+F*g
            k=m[8+i]*D
            U=V[i]+F
            h=U+k*(H-B[i]-L)
            g=2*L/(h+sqrt(h*h+4*k*U*L)) if h>=0 else (sqrt(h*h+4*k*U*L)-h)/(2*k*U)
            M[i]=V[i]*g
            new=B[i]+(H-B[i])*k*g/(1+k*g)
            require(M[i]>=0 and B[i]<=new<=H,'binding')
            B[i]=new
        net-=F*g
        require(abs(net-M.sum()-B.sum())<=1e-10,'prefix balance')
        rows.append(([b-a,b+a,b*b-a*a],Q,[*list(B/H),g],p,s[:,0],s[:,1]))
    geom,Q,upt,p,sr,st=map(np.array,zip(*rows))
    if assay:
        return np.column_stack((np.log(Q),upt[:,2]))
    return [geom[1:]/geom[0],Q,upt,p,sr,st]

def restrict(data):
    return data[:3]+[data[3][:,1::2]]+[s.reshape(16,-1,2).mean(2) for s in data[4:]]

def errors(data,target):
    return np.array([np.abs(x/y-1 if i<2 else x-y).mean() for i,(x,y) in enumerate(zip(data,target))])
