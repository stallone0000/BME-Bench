def decode(a,sensors,y):
    # Exact joint piecewise-constant fault and beat MAP, retaining the
    # episode-wide preset. Continuous contamination is integrated out.
    B,T,N=y.shape
    G,D,C=a['gain'].shape
    K=len(a['init'])
    H=a['hazard'].shape[-1]
    v=np.zeros((B,G,D,H,K))
    v[:,:,:,0]=likelihood(sensors[-1],y[:,0])*a['prior'][:,None,None]*a['entry'][:,None]*a['init']
    back=[]
    for t in range(1,T):
        p=t%4
        edge=likelihood(sensors[p],y[:,t])
        edge*=a['cardio'][p][:,None,:]
        h=a['hazard'][p][...,None]
        # Every contact transition resets the residence counter.
        exit_values=v*h
        leave=exit_values.max(3)
        source=(np.arange(D)[:,None]*H+exit_values.argmax(3))*K+np.arange(K)
        blocks=np.moveaxis(np.diagonal(edge,axis1=2,axis2=4),-1,2).copy()
        edge*=a['change'][p][:,None,:,None]
        jump=edge.reshape(B,G,D*K,D*K)
        jump*=leave.reshape(B,G,D*K,1)
        stay=(v[:,:,:,:-1]*(1-h[:,:-1]))[...,None]*blocks[:,:,:,None]
        w=np.empty_like(v)
        ptr=np.empty(v.shape,dtype=np.int16)
        w[:,:,:,0]=jump.max(2).reshape(B,G,D,K)
        ptr[:,:,:,0]=np.take_along_axis(source.reshape(B,G,D*K),jump.argmax(2),axis=2).reshape(B,G,D,K)
        w[:,:,:,1:]=stay.max(-2)
        ptr[:,:,:,1:]=stay.argmax(-2)+(np.arange(D*H).reshape(D,H,1)[:,:-1]*K)
        v=unit(w)
        back.append(ptr.reshape(B,G,D*H*K))
    z=v.reshape(B,-1).argmax(1)
    g,z=divmod(z,D*H*K)
    idx=np.empty((B,T),dtype=int)
    for t in reversed(range(T)):
        idx[:,t]=z%K
        if t:
            z=back[t-1][np.arange(B),g,z]
    return np.eye(K)[idx]


def recover(a):
    sensors=[compile_sensor(a,p,False) for p in range(4)]
    sensors.append(compile_sensor(a,0,True))
    return np.concatenate([decode(a,sensors,a['y'][i:i+128])
                           for i in range(0,len(a['y']),128)])
