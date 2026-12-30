import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr

# Pixel pitch, slab thickness, PSF sigma, noise SD, nominal enhancement.
profiles = {
    'reference': (.72,2,.85,3,65),
    'fine': (.6,1,.95,3.4,64),
    'thick': (.83,4,.8,3,66),
    'truncated_field_ends': (.74,2,.77,3.3,60),
    'repeated_queries': (.68,1.5,.9,3,63),
    'motion': (.75,2,.9,4,63),
    'oblique': (.69,1.5,1,4,62),
    'streak': (.8,2.5,.9,4.5,61),
    'low_contrast': (.7,2,.95,3.7,49),
    'lateral_contact': (.69,2,.8,3.5,65),
    'serial': (.75,2,.9,3.5,66),
    'defocus': (.9,3,1.3,3.6,64),
}
Y,X = np.indices((120,144))+.5

def volume(name,j):
    r = np.random.default_rng(6239017+101*list(profiles).index(name)+j)
    u,n = r.uniform,r.normal
    p,d,blur,noise,contrast = profiles[name]
    artifact = np.random.default_rng(r.integers(2**32))
    motion = n(0,.29,(18,2))
    motion[7:12] += u(.8,1.5,2)*r.choice([-1,1],2)
    if name=='motion':
        motion[::3] += [2.1,-1.8]
    targets = []
    layers = [[] for _ in range(18)]
    props = [[] for _ in layers]
    sites = np.array([[25,28],[69,24],[115,29],[28,88],[73,86],[117,87]],float)+u(-6,6,(6,2))
    for k,site in enumerate([*sites,np.array([88,55])+u(-5,5,2)]):
        vessel = k==6
        L = int(r.integers(4,9))
        if name=='thick': L=3+k%3
        if name=='fine': L=7+k%3
        start = int(r.integers(0,19-L))
        if name=='truncated_field_ends': start=0 if k%2 else 18-L
        if name=='serial' and k<2:
            L,start,site=6,3+6*k,sites[0]+u(-1,1,2)
        if name=='lateral_contact' and k<2:
            L,start,site=7,4,sites[0]+[k*12,0]
        if vessel: L,start=18,0
        axes = u(6.6,10.4,2)/(2*p)
        slope = n(0,.24,2).clip(-.5,.5)
        if name=='oblique' and not vessel: slope += r.choice([-1,1],2)*.65
        if name=='lateral_contact' and k<2:
            axes=np.array([6.1,5.6])
            slope=np.array([.1,.15])
        theta,phase,amp = u(0,np.pi),u(-.24,.24),contrast+u(-6,6)
        c,s=np.cos(theta),np.sin(theta)
        truth=[]
        for i in range(L):
            z=start+i
            t=i-(L-1)/2+phase
            x,y=site+slope*t+motion[z]
            f=1 if vessel else np.sqrt(1-(2*t/L)**2)
            A,B=axes*f*u(.987,1.013,2)
            a,b=np.hypot(A*c,B*s),np.hypot(A*s,B*c)
            layers[z].append((x,y,A,B,c,s,np.sqrt(a*b),amp*(.66+.34*f)))
            truth.append([z,x-a,y-b,x+a,y+b])
            if 0<i<L-1 and r.random()<(.14 if name=='motion' else .09): continue
            for q in range(1+int(r.random()<(.9 if name=='repeated_queries' else .22))):
                props[z].append([x+n(0,.72),y+n(0,.72),2*a*u(.78,1.24),2*b*u(.78,1.24),u(.38,.98)])
        if not vessel: targets.append(np.array(truth))
    frames=[]
    for z,layer in enumerate(layers):
        signal=np.zeros_like(X)
        for x,y,A,B,c,s,h,v in layer:
            sl=np.s_[max(0,int(y)-16):int(y)+17,max(0,int(x)-16):int(x)+17]
            dx,dy=X[sl]-x,Y[sl]-y
            radius=np.hypot((dx*c+dy*s)/A,(dy*c-dx*s)/B)
            signal[sl]=np.maximum(signal[sl],v*ndtr((1-radius)*h/blur))
        bg=38+4*np.sin(X/25+z*.12)+3*np.cos(Y/21)
        bg=bg+(1.8 if name=='streak' else .6)*np.sin(.38*Y+.14*X+u(0,6))
        # Coherent reconstruction bands with slice-varying phase and pitch.
        for coordinate in (X[:1],Y[:,:1]):
            wave = artifact.uniform(.34,.83)*coordinate+artifact.uniform(0,2*np.pi)
            bg += artifact.uniform(4,8)*np.sin(wave)
            bg += artifact.normal(0,2,coordinate.shape)
        hu=bg+signal+n(0,noise,X.shape)+gaussian_filter(n(0,3,X.shape),1)
        for _ in range(1 if name!='repeated_queries' else 5):
            props[z].append([u(2,142),u(2,118),u(5,15),u(5,15),u(.12,.78)])
        r.shuffle(props[z])
        frames.append((z,hu.clip(-200,300).astype('f'),np.asarray(props[z],'f')))
    return (frames,(p,p,d),blur),targets
