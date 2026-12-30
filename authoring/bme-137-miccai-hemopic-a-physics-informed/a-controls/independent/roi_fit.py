import numpy as np

def fit_scan(data,arterial):
    y=data['scan']
    B,R,_,T=y.shape
    N=B*R
    n=np.arange(T)
    missing=np.isnan(y)
    filled=y.copy().reshape(-1,T)
    for row in filled:
        valid=np.isfinite(row)
        row[~valid]=np.interp(n[~valid],n[valid],row[valid]) if valid.any() else 0.
    left,right=np.moveaxis(data['psf'],-1,0)
    center=1-left-right
    clean=filled.reshape(y.shape)
    local=clean
    for _ in range(20):
        local=(clean-left*np.roll(local,1,1)-right*np.roll(local,-1,1))/center
    target=local.reshape(N,-1)
    conf=(~missing)*center**2
    conf*=np.where(((left>0)&np.roll(missing,1,1))|((right>0)&np.roll(missing,-1,1)),.25,1)
    conf=conf.reshape(N,-1)
    f,v,d,s=data['prior'].reshape(N,4).T
    prior=np.zeros((N,10))
    prior[:,0]=np.log(60*v/f)
    prior[:,1]=np.log(14)
    prior[:,3]=d
    prior[:,4]=s
    prior[:,5]=.125
    std=np.array([np.hypot(.08,.23),.51,.13,.85,.19,.075,.016,.013,.016,.013])
    lower=np.array([.3,.7,-1.38,0,0,0,-.15,-.15,-.15,-.15])
    upper=np.array([3.2,3.68,.91,7,1,.4,.15,.15,.15,.15])
    x=prior.clip(lower,upper)
    design=np.kron(np.eye(2),np.vstack([np.ones(T),np.linspace(-1,1,T)]))
    lag=data['lag'].reshape(N,1)
    strip=np.arange(N)[:,None]//R
    dt=float(data['dt'])
    def forward(x):
        logm,logtau,loga,delay,share,blood=x[:,:6].T[:,:,None]
        def sample(t):
            j=np.floor(t).astype(int)
            a=arterial[strip,j.clip(0,T-1)]
            return a+(t-j)*(arterial[strip,(j+1).clip(0,T-1)]-a)
        u=np.exp(loga)*((1-share)*sample(n-delay)+share*sample(n-delay-lag))
        ratio=np.maximum(.02,1+(data['reset'][None,:2,None]-1)*np.exp(-dt*n/np.exp(logtau[:,None])))
        z=ratio*dt/np.exp(logm[:,None])
        scale=np.exp(-np.cumsum(z,axis=-1))
        inc=-np.expm1(-z)*u[:,None]/ratio
        tissue=np.zeros_like(z)
        tissue[:,:,1:]=(scale*np.cumsum(inc/scale,axis=-1))[:,:,:-1]
        return ((1-blood[:,None])*tissue+blood[:,None]*u[:,None]).reshape(N,-1)+x[:,6:]@design
    diag=np.arange(10)
    for iteration in range(17):
        pred=forward(x)
        residual=target-pred
        J=np.empty((N,10,2*T))
        J[:,6:]=design
        for i in range(6):
            trial=x.copy()
            trial[:,i]+=1e-5
            J[:,i]=(forward(trial)-pred)*1e5
        noise=max(float(data['sigma'])*1.25,.028*.68**iteration)
        weight=conf/(1+(residual/(2.6*noise))**2)
        reg=(noise/std)**2
        normal=(J*weight[:,None])@J.transpose(0,2,1)
        normal[:,diag,diag]*=1+.045*.66**iteration
        normal[:,diag,diag]+=reg
        rhs=(J@(weight*residual)[...,None])[...,0]+reg*(prior-x)
        step=np.linalg.solve(normal,rhs[...,None])[...,0]
        x=(x+step).clip(lower,upper)
    m,tau,amp=np.exp(x[:,:3]).T
    flow=np.exp((np.log(f)/.23**2+np.log(60*v/m)/.08**2)/(1/.23**2+1/.08**2))
    return np.column_stack((flow,flow*m/60,tau,amp,x[:,3:6])).reshape(B,R,7).clip(
        [3,.18,2,.25,0,0,0],[140,13,40,2.5,7,1,.4])
