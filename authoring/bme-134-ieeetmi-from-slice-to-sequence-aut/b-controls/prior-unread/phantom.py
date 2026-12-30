import numpy as np
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter

# p, d, edge sigma, white noise, translation amplitude
SPEC = {
    'routine': (.75,2,.83,2.3,.35),
    'thin': (.62,1,.82,2,.4),
    'thick': (.83,4,.76,2.1,.45),
    'truncated_field_support': (.78,2,.85,2.2,.5),
    'duplicate_peaks': (.7,1.6,.9,2.3,.55),
    'broad_psf': (.71,2.5,1.29,2.6,.6),
    'low_enhancement': (.74,2,.94,3,.6),
    'respiratory_step': (.8,3,.92,2.6,2.9),
    'vessel_bed': (.84,2,1.,2.9,.7),
    'lateral_contact': (.73,1.6,.92,2.6,.55),
    'axial_neighbors': (.77,2.2,.89,2.7,.55),
    'streak_dropout': (.87,3,.96,3.6,.85),
}
Y,X = np.mgrid[:120,:144]+.5

def make(j,k):
    rng = np.random.default_rng([735192,j,k])
    u,n = rng.uniform,rng.normal
    p,d,blur,noise,amp = list(SPEC.values())[j]
    p = float(np.clip(p+u(-.03,.03),.6,.9))
    blur = float(np.clip(blur+u(-.07,.07),.65,1.3))
    shifts = n(0,.27,(18,2)) + np.sin(np.arange(18)[:,None]*.67)*u(-amp,amp,2)
    if j==7:
        shifts[5:10] += [amp,-amp*.65]
    positions = np.array([[26,30],[71,31],[117,32],[29,86],[73,85],[116,85]])+u(-6,6,(6,2))
    truth = {}
    sections = [[] for _ in range(18)]
    for i,c in enumerate(positions):
        vessel = i==5
        L = int(rng.integers(3,6) if j==2 else rng.integers(7,10) if j==1 else rng.integers(4,10))
        start = int(rng.integers(19-L))
        if j==3 or i==4:
            start = 0 if (k+i)%2 else 18-L
        radii = u(3.2,5.35,2)/p
        slope = u(-.48,.48,2)
        if j==9 and i in (0,1):
            start,L = 4,8
            c = positions[0] + [i*8.45/p,0]
            radii = np.array([4.3,4.1])/p
            slope = np.array([.3,-.2])
        if j==10 and i in (0,1):
            start,L = 3+6*i,6
            c = positions[0]+[i*1.8,i*.6]
        if vessel:
            start,L = 0,18
        else:
            truth[i+1] = {}
        phase,rho = u(-.24,.24),u(-.23,.23)
        peak = u(37,49) if j==6 else u(51,78)
        for h in range(L):
            z = start+h
            t = h-(L-1)/2+phase
            f = 1 if vessel else np.sqrt(1-(2*t/L)**2)
            a,b = radii*f*u(.982,1.018,2)
            x,y = c+slope*t+shifts[z]
            if not vessel:
                truth[i+1][z] = np.array([x-a,y-b,x+a,y+b])
            sections[z].append((x,y,a,b,rho,peak*(.76+.24*f),h in (0,L-1)))
    frames = []
    for z,objects in enumerate(sections):
        bg = u(24,46)+.033*X-.019*Y+gaussian_filter(n(0,3,X.shape),1.2)
        bg += (3.4 if j==11 else .85)*np.sin(.27*X+.16*Y+u(0,6))
        signal = np.zeros_like(X)
        proposals = []
        for x,y,a,b,rho,contrast,end in objects:
            dx,dy = (X-x)/a,(Y-y)/b
            r = np.sqrt((dx**2+dy**2-2*rho*dx*dy)/(1-rho**2))
            signal = np.maximum(signal,contrast*ndtr((1-r)*np.sqrt(a*b)/blur))
            if not end and u() < (.24 if j==11 else .055):
                continue
            for _ in range(1+int(u()<(.95 if j==4 else .32))):
                proposals.append([x+n(0,1),y+n(0,1),2*a*u(.79,1.25),2*b*u(.79,1.25),u(.32,.98)])
        for _ in range(13 if j==4 else 3):
            proposals.append([u(0,144),u(0,120),u(5,17),u(5,17),u(.06,.81)])
        rng.shuffle(proposals)
        hu = np.clip(bg+signal+n(0,noise,X.shape),-200,300).astype('f')
        frames.append((z,hu,np.array(proposals,dtype='f')))
    return (frames,(p,p,d),blur),truth
