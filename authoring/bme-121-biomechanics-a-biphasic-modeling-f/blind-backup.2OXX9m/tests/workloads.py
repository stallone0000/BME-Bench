import numpy as np

# Two specimens per regime. Clock periods, curvature and corruption masks
# vary independently of stiffness and radial coupling.
design = [
    ('thin',16,.395,.083,254,18,2.54,6.4,.085,.39,.0031,0),
    ('thin',20,.378,.089,224,13,1.85,5.7,.106,.47,.0022,1),
    ('thick',18,.255,.151,177,10,1.56,4.8,.075,.36,.0041,1),
    ('thick',22,.268,.159,213,16,2.15,5.3,.095,.42,.0027,0),
    ('stiff',24,.324,.124,269,19,2.72,6.9,.067,.45,.0039,0),
    ('stiff',16,.348,.132,262,17,2.34,6.1,.118,.41,.0024,1),
    ('compliant',20,.293,.128,159,9,1.41,4.2,.063,.44,.0033,0),
    ('compliant',18,.315,.118,166,11,1.78,4.5,.089,.38,.0021,1),
    ('low_flow',22,.337,.136,201,14,2.25,5.8,.079,.49,.00149,1),
    ('low_flow',16,.302,.113,233,15,1.93,5.1,.115,.34,.00168,0),
    ('high_prestretch',20,.36,.115,189,12,1.65,5.2,.136,.46,.0046,1),
    ('high_prestretch',24,.32,.14,221,16,2.36,6.3,.132,.395,.0036,0),
]

def generate(i, solve):
    family,n,a,h,*m=design[i]
    rng=np.random.default_rng(813527+i)
    j=np.arange(15)
    order=[j,j[::-1],rng.permutation(j),np.r_[j[::2],j[1::2][::-1]]][i%4]
    p=(np.linspace(1.35,18.45,15)+rng.uniform(-.32,.32,15))[order]*rng.uniform(.962,1.01)
    sig=np.array([.00040,.00085,.005,.000090,.00043])
    ps=[.04,.075,.10][i%3]
    case=dict(n=n,a0=a,b0=a+h,sigma=sig.tolist(),p_std=ps)
    x=solve(case,m,p)
    q,r,s,mid=x[:,-4:].T
    y=np.column_stack([np.log(r/a),np.log((s-r)/h),np.log(-2*np.pi*q),
                       (x[:,n//2]-(x[:,0]+x[:,n])/2)/(s-r),mid])
    y[:,:2]+=((-1)**i*.011+(-1)**(i//2)*.0097*(j/7-1))[:,None]
    period=[5,10.9,7.3,9.1,6.25,11][i%6]
    angle=(-1)**i*2*np.pi*j/period+[.025,-.021,-.012,.019][i%4]*(j-7)**2
    noise=rng.uniform(1.38,1.45)*np.sin(angle[:,None]+rng.uniform(0,2*np.pi,6))
    noise+=rng.normal(0,.00004,(15,6))
    case['pressure']=(p+ps*np.clip(noise[:,5],-2.8,2.8)).tolist()
    bad=[p.argsort()[:4],p.argsort()[-4:],rng.choice(j,4,replace=False)][i%3]
    noise[bad,:5]+=rng.choice([-1,1],5)*rng.uniform(10,19,(4,5))
    rows=(y+sig*noise[:,:5]).tolist()
    for k in rng.choice(j,5,replace=False):
        rows[k][rng.integers(2,5)]=None
    case['readings']=rows
    return case,np.array(m,float)
