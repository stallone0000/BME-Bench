import numpy as np

# sector count, points, respiratory excursion, period, angular pitch,
# acceleration, jerk, aperture, scenario displacement, obstruction peak
regimes = [
 ("short_cycle",8,96,3.7,2.63,1.9,.8,1.,1.5,1.3,.46),
 ("long_cycle",8,128,4.2,6.31,1.9,.8,1.,1.5,1.4,.46),
 ("stiff_gantry",8,112,2.7,4.43,2.,.42,.39,1.6,1.7,.45),
 ("agile_gantry",9,128,3.,3.62,1.6,1.4,1.9,1.4,1.3,.48),
 ("tight_aperture",8,144,2.9,4.73,1.9,.85,.82,.79,1.3,.47),
 ("workload_surge",9,96,3.4,3.96,1.7,.9,.9,1.24,1.2,.43),
 ("distal_shift",8,128,2.,3.77,2.1,.74,.7,1.7,2.5,.43),
 ("phase_wrap",8,96,4.6,3.13,1.9,.85,1.,1.6,1.2,.48),
 ("organ_shadow",8,128,2.7,4.08,2.,.8,.9,1.6,1.3,.68),
 ("organ_motion",9,144,4.1,5.16,1.7,.8,.9,1.5,1.2,.58),
 ("dense_target",9,192,3.,4.28,1.7,.75,.8,1.4,1.7,.45),
 ("full_catalogue",12,112,2.8,3.83,1.5,.95,1.1,1.3,1.5,.45),
]
limits = [[.67,.67,1.3,80.]]*12

def generate(i):
    name,s,m,amp,period,pitch,acc,jerk,width,shift,peak=regimes[i]
    r=np.random.default_rng(409367+113*i)
    n=s*18
    a=np.arange(n)
    th=np.deg2rad(a*pitch)[:,None]
    ph=np.arange(8)[:,None,None]*np.pi/4
    x,y,z=r.uniform(-1,1,(3,m))
    base=130+4*np.cos(th*2+.6)
    depth=base+6*(x*np.cos(th)+y*np.sin(th))+3*z
    moving=depth+amp*np.sin(ph+.8*z+.4*th)*np.cos(th-.6)
    wet=moving+np.array([0,-1,1])[:,None,None,None]*shift*(1+.17*x)
    shadow=x*np.sin(th)-y*np.cos(th)+.45*np.cos(3*th)+(.65 if i==9 else .25)*np.cos(ph)
    q=.046+peak*np.exp(-6*shadow**2)*(.63+.37*np.cos(2*th+z+.6*ph))
    spots=r.integers(45,104,n)
    mu=r.integers(46,100,n)
    if i==5:
        mu[::4]+=94
    windows=[]
    for k in range(s):
        group=[]
        for j in range(40 if i==11 else 18):
            length=7+j%3 if j%5 else 7
            start=18*k+int(r.integers(0,18-length))
            center=round(float(base[start+3,0]))+3+int(r.integers(-5,6))
            ranges=center+2*(length-1)-4*np.arange(length)
            if windows:
                ranges[0]=max(ranges[0],9+max(r[-1] for _,r in windows[-1]))
            group.append((start,ranges))
        windows.append(group)
    if i==7:
        wet[:,:,::7,::9]=130.
        q[:,::7,::9]=1.
    return dict(windows=windows,pitch=pitch,spots=spots,mu=mu,levels=16,
        machine=dict(v_max=5.,a_max=acc,a_min=-acc,j_max=jerk),window=width,
        up=5.5,down=.62,wet=wet,obstruction=q,period=period,
        phase0=float(np.nextafter(1.,0.)) if i==7 else float(r.random()),
        band=6.,goal=float(round(s*(1.10 if peak>.5 else 1.2))),floor=1.,
        limits=list(limits[i]))
