from pathlib import Path
s=Path("old.py").read_text()
s=s.replace('from scipy.ndimage import gaussian_filter','')
start=s.index('def locate')
end=s.index('def deformation')
s=s[:start]+'''def locate(e,w):
    # Search across missing sectors as well as measured sectors. Use the
    # visible template energy to compare scores for different shadow sizes.
    f=1-.3*wall
    rad=e[...,0]*cos+e[...,1]*sin
    numerator=(w*f*rad).sum(2)
    density=(w*f*f).sum(2)
    score=[]
    for width in (1.2,1.85):
        kt=np.exp(-.5*((np.arange(6,16)[:,None]-time.ravel())/3.3)**2)
        ki=np.exp(-.5*((np.arange(1,7)[:,None]-level.ravel())/1.42)**2)
        da=(np.arange(16)[:,None]-sector.ravel()+8)%16-8
        kj=np.exp(-.5*(da/width)**2)
        def corr(x,k):
            a=((kt**k) @ x.reshape(T,-1)).reshape(-1,R,A)
            return (ki**k) @ a @ (kj**k).T
        score.append((corr(numerator,1)+5)/np.sqrt(1.5+corr(density,2)))
    idx,t,r,j=np.unravel_index(np.argmax(score),(2,10,6,16))
    return np.array([t+6,r+1,j,3.5,1.45,1.35+.5*idx,4.,.68,0.,0.,0.,0.,0.])

''' +s[end:]
s=s.replace('def deformation(p):','def deformation(p, jac=False):').replace('    return rho[...,None]*np.stack','    direction=np.stack')
s=s.replace('prior=np.array','''    field=rho[...,None]*direction
    if not jac:
        return field
    # Differentiate the packet in material coordinates away from the seam.
    dt0=dt/st**2
    dj0=dj/sj**2-delay*dt0
    di0=dr/si**2-tilt*dt0+shear*dj0
    factors=[dt0,di0,dj0,dt0*dt/st,dr**2/si**3,dj**2/sj**3,
             np.ones_like(dt)/amp,wall/gain]
    columns=[field*x[...,None] for x in factors]
    columns.extend([rho[...,None]*np.stack([-sin,cos,0*sin],-1),
                    rho[...,None]*np.array([0,0,1])])
    columns.extend(field*x[...,None] for x in (-dr*dj0,dj*dt0,dr*dt0))
    return field,columns

def information(columns,w):
    # Eliminate translation via a block Schur complement. Work on contiguous
    # arrays to avoid materializing a projected Jacobian at every iteration.
    m=len(columns)
    j=np.asarray(columns,dtype=np.float32).reshape(m,T,R,2*A,3)
    w=w.astype(np.float32).reshape(T,R,2*A)
    jw=j*w[None,...,None]
    h=jw.reshape(m,-1)@j.reshape(m,-1).T
    totals=jw.sum(3)
    mass=w.sum(2)
    xy=(totals[...,:2]/np.sqrt(mass.clip(1e-6))[None,...,None]).reshape(m,-1)
    axial=totals[...,2].sum(2)/np.sqrt(mass.sum(1).clip(1e-6))
    return h-xy@xy.T-axial@axial.T

prior=np.array''')
s=s.replace('def fit(net,c,y,joint=True):','def fit(net,c,y):').replace('12 if joint else 8','11').replace('it==5 and joint','it==4').replace('[0,5]','[0,4]')
s=s.replace('patch=deformation(p)','patch,derivative=deformation(p,True)').replace('J.extend((deformation(p+.005*d)-patch)/.005 for d in np.eye(len(p)))','J.extend(derivative)')
s=s[:s.index('        mat=project')]+'        H=information(J+[r],w)\n'+s[s.index('        inc='):]
Path('fast.py').write_text(s)
