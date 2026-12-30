from physics import *

# geometry, material, clock and detector settings
design=[
(16,.265,.143, [168,17,1.4,4.4,.109,.46,.0039,0,.023,.0045,1.53],5.3,.022,.45),
(24,.375,.103, [248,11,2.5,6.2,.054,.35,.0023,1,.017,.010,1.08],9.6,-.021,.21),
(20,.325,.126, [216,13,1.7,5.4,.086,.41,.0032,1,.005,.025,1.41],7.8,.016,.36),
(18,.285,.152, [192,19,2.3,4.1,.129,.49,.0043,0,.009,.018,.83],10.5,-.024,.16),
(22,.35,.115, [235,14,1.2,6.7,.072,.38,.0028,0,.019,.027,1.61],6.3,-.012,.47),
(16,.30,.105, [156,9,2.1,5.2,.116,.44,.0046,1,.026,.016,.95],8.9,.024,.28),
(24,.39,.132, [263,16,2.7,3.6,.042,.33,.0018,1,.004,.011,1.32],10.9,.019,.41),
(20,.256,.092, [184,12,1.6,5.9,.095,.48,.0036,0,.010,.0035,1.15],5.6,-.018,.19),
(18,.338,.133, [205,15,1.8,5.7,.091,.43,.0034,1,.021,.007,1.24],7.1,-.017,.32),
(22,.312,.112, [181,12,2.4,4.7,.118,.39,.0041,0,.006,.022,1.17],6.8,.023,.24),
(20,.366,.142, [226,18,1.5,4.9,.066,.36,.0025,1,.024,.021,1.45],9.2,-.022,.43),
(16,.294,.119, [197,10,2.2,6.1,.103,.45,.0037,0,.007,.005,.91],5.8,.020,.17)]

# Additional stress schedules on matched vessels, one per kinetic family.
schedules=[(i,121100+i) for i in range(len(design))]
schedules.extend((i,7319284+i) for i in (1,2,4,11))

def specimen(index,solve):
    i,seed=schedules[index]
    n,a,h,m,T,B,alpha=design[i]
    rng=np.random.default_rng(seed)
    sigma=np.array([.00040,.00085,.005,.000090,.00043])
    ps=.044+.007*(i%8)
    c=dict(a0=a,b0=a+h,n=n,p_std=ps,sigma=sigma.tolist(),regime={ (True,False):'luminal_capture', (False,True):'outer_capture',
                    (True,True):'rapid_fixation', (False,False):'slow_washout'}[m[8]>=.013,m[9]>=.013])
    P=(np.linspace(1.35,18.45,15)+rng.uniform(-.26,.26,15))*rng.uniform(.965,1.01)
    perm=rng.permutation(15) if i%3 else np.r_[0:15:2,13:0:-2]
    x=solve(c,m[:8],P)[perm]
    P=P[perm]
    q,u,v,mid=x[:,-4:].T
    y=np.stack([np.log(u/a),np.log((v-u)/h),np.log(-2*np.pi*q),
                (x[:,n//2]-(x[:,0]+x[:,n])/2)/(v-u),mid],axis=1)
    j=np.arange(15)[:,None]
    noise=rng.uniform(1.38,1.45)*np.sin(rng.uniform(0,2*np.pi,6)+(-1)**i*2*np.pi*j/T+B*(j-7)**2)
    noise+=rng.normal(0,.00004,noise.shape)
    c['pressure']=(P+ps*noise[:,0].clip(-2.8,2.8)).tolist()
    bad=P.argsort()[i:i+4] if i%2 else rng.choice(15,4,replace=False)
    noise[bad,1:]+=rng.choice([-1,1],5)*rng.uniform(10,19,(4,5))
    y+=noise[:,1:]*sigma
    y[:,:2]+=rng.uniform(-.012,.012)+rng.uniform(-.010,.010)*(j/7-1)
    c['readings']=y.tolist()
    for row in rng.choice(15,5,replace=False):
        c['readings'][row][rng.integers(2,5)]=None
    for name,levels in [('pulses',[.9,.4,0,1,0,.7,.3,0,0,.95,.6,0,.2,0]),
                        ('protocol',[0,1,.85,0,.5,0,.9,1,0,0,.3,1,0,0,0,0])]:
        if i>=8:
            # Alternate bolus and chase order in the additional histories.
            levels[1:8]=levels[1:8][::-1]
        L=len(levels)
        p=rng.uniform(2,21,L)
        p[:5]=[2,18+(i%8)*.5,1.5,14,14]
        p[7]=22
        dur=rng.uniform(18,60,L)
        dur[[0,7]]=18,60
        c[name]=np.stack([p,dur,levels],axis=1).tolist()
    cmds=np.array(c['pulses'])
    if i%2:
        cmds[:,2]=np.r_[0,cmds[:-1,2]]
    assay=history(c,m,cmds,solve)
    raw=np.stack([np.log(assay[1]),assay[2][:,2]],axis=1)
    prev=np.zeros(2)
    for row in raw:
        prev=alpha*prev+(1-alpha)*row
        row[:]=prev
    obs=raw[[0,2,4,5,7,9,11,13]]+rng.uniform(-.006,.006,2)+rng.normal(0,2e-9,(8,2))
    obs[rng.choice(8,2,replace=False)]+=rng.choice([-1,1],(2,2))*rng.uniform(.014,.035,(2,2))
    c['detector']=obs.tolist()
    return c,m
