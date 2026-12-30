import numpy as np

axes = 'Geometry Flux Uptake Pressure Radial Hoop'.split()
limits = dict(pooled=[0.67, 0.585, 0.655, 1.23, 1.24, 1.245],
              luminal_capture=[0.855, 0.73, 0.87, 1.505, 1.265, 1.55],
              outer_capture=[0.775, 0.61, 0.705, 1.245, 1.27, 1.24],
              rapid_fixation=[0.97, 0.755, 0.87, 1.49, 1.265, 1.625],
              slow_washout=[0.785, 0.63, 0.735, 1.295, 1.255, 1.145])
G=np.array([[.0089,.0193,.0295],[.0193,.9925,.0749],[.0295,.0749,.418]])
t=(1+np.array([-1,1])/np.sqrt(3))/2
N=np.stack([1-t,t])

def check(ok,msg):
    if not np.all(ok):
        raise ValueError(msg)

def audit(c,m,p,x):
    n=c['n']
    check(x.shape==(n+5,) and np.isfinite(x).all(),'state')
    u=x[:n+1]
    q,a,b,mid=x[-4:]
    check(0<a<b and q<0,'orientation')
    nodes=np.linspace(a,b,n+1)
    R=nodes-u
    check(np.diff(R)>0,'material folding')
    check(np.abs(R[[0,-1]]-[c['a0'],c['b0']])<=1e-8,'endpoints')
    C,K,beta,gamma,s,f,k0,mode=m
    h=(b-a)/n
    def interp(y):
        return np.stack([y[:-1],y[1:]],axis=1)@N
    r=interp(nodes)
    lr=h/np.diff(R)[:,None]
    lt=r/interp(R)
    phi=1-(1-f)/(lr*lt)
    check((phi>0)&(phi<1),'porosity')
    k=.001*k0*((1-f)/(1-phi))**2*(phi/f)**3
    hoop=1+s*np.linspace(-.5,.5,n+1)
    L=np.stack([lr*(interp(hoop**(-mode))@N),lt*(interp(hoop)@N),np.ones_like(r)],axis=-1)
    J=L.prod(-1)
    check(J>0,'Jacobian')
    S=L**2/J[:,:,None]**(2/3)
    E=(S-1)/2
    v=S*(E@G)
    d=J-1
    l=np.maximum(d,0)+1e-12
    W=np.where(d>0,(beta*gamma*l**(gamma-1)+d)*np.exp(beta*l**gamma+d*d/2),(J-1/J)/2)
    stress=(C/J*np.exp((E*(E@G)).sum(-1)))[:,:,None]*(v-v.mean(-1,keepdims=True))+K*W[:,:,None]
    check(np.isfinite(stress),'stress')
    local=(stress[:,:,1]+q/k)@N.T*h/2+(stress[:,:,0]*r).mean(1)[:,None]*[-1,1]
    check(abs(np.r_[local[:,0],0]+np.r_[0,local[:,1]])<=1e-7,'nodal forces')
    drops=-q*h*(1/(k*r)).mean(1)
    check(drops>0,'pressure drop')
    pressure=drops[::-1].cumsum()[::-1]
    check(abs(pressure[0]-p)<=1e-7 and abs(pressure[n//2]/p-mid)<=1e-7,'pressure')
    A=np.pi*(c['b0']**2-c['a0']**2)
    check(abs(np.pi*h*(r*(1-phi)).sum()/(A*(1-f))-1)<=1e-6,'solid area')
    w=np.interp(np.hypot(c['a0'],c['b0'])/np.sqrt(2),R,nodes)
    V=np.pi*np.diff(np.square([a,w,b]))-(1-f)*A/2
    check(V>0,'pore volume')
    return V,-2*np.pi*q,[b-a,b+a,b*b-a*a],pressure[1:],stress[:,:,:2].mean(1)

def history(c,m,commands,solve):
    H=.12*np.pi*(c['b0']**2-c['a0']**2)
    B=np.zeros(2)
    M=np.zeros(2)
    balance=0.
    rows=[]
    for p,D,g in commands:
        fi,fo=B/H
        z=(fi+fo)/2
        wall=np.array(m[:8],float)
        wall[[0,1,6]]*=[1+.55*z,1+.90*z,np.exp(-m[10]*z)]
        wall[4]+=.06*(fi-fo)
        states=np.asarray(solve(c,wall,[p/3,2*p/3,p]),float)
        check(states.shape==(3,c['n']+5) and np.isfinite(states).all(),'bridge')
        V,Q,geom,press,stress=audit(c,wall,p,states[-1])
        F=Q*D
        balance+=F*g
        for j in range(2):
            total=M[j]+F*g
            k=m[8+j]*D
            a=k*(V[j]+F)
            b=V[j]+F+k*(H-B[j]-total)
            root=np.sqrt(b*b+4*a*total)
            g=2*total/(root+b) if b>=0 else (root-b)/(2*a)
            M[j]=V[j]*g
            old=B[j]
            B[j]+=(H-old)*k*g/(1+k*g)
            check(M[j]>=0 and old<=B[j]<=H,'binding')
        balance-=F*g
        check(abs(balance-B.sum()-M.sum())<=1e-10,'prefix balance')
        rows.append((geom,Q,[*list(B/H),g],press,stress[:,0],stress[:,1]))
    data=list(map(np.asarray,zip(*rows)))
    data[0]=data[0][1:]/data[0][0]
    return data

def target(c,m,solve):
    y=history(dict(c,n=2*c['n']),m,c['protocol'],solve)
    y[3]=y[3][:,1::2]
    for j in (4,5):
        y[j]=y[j].reshape(16,-1,2).mean(2)
    return y

def errors(x,y):
    return np.array([abs(a/b-1 if j<2 else a-b).mean() for j,(a,b) in enumerate(zip(x,y))])
