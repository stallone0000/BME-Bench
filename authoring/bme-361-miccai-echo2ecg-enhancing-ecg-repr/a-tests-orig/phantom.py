"""Paired electrical and mechanical phantoms. Each row describes a held-out shift."""
import numpy as np

# RR offset, drift, EMG, burst chance, ectopy, T inversion, axis spread,
# foreshortening, contour failure, angular bias, dilation, dysfunction
calibration = (0, .09, .022, .09, .04, .08, .18, .08, .08, .12, 0, 0)
sites = [
    (-.09,.21,.024,.12,.04,.12,.21,.12,.10,.20,.2,.15),
    (.08,.08,.048,.15,.05,.09,.25,.17,.12,.25,-.15,.1),
    (0,.11,.025,.32,.06,.11,.21,.15,.17,.30,.35,.4),
    (.04,.12,.028,.10,.145,.14,.20,.12,.08,.35,.1,.2),
    (-.05,.10,.021,.12,.06,.58,.28,.11,.10,.30,.2,.55),
    (0,.12,.032,.14,.05,.20,.48,.13,.13,.22,-.2,-.3),
    (.07,.13,.026,.12,.05,.12,.23,.23,.09,.33,.25,.12),
    (0,.12,.030,.14,.07,.10,.20,.10,.24,.30,.45,.35),
    (-.07,.10,.026,.14,.06,.13,.25,.12,.12,.72,.12,.1),
    (.02,.13,.030,.16,.08,.14,.22,.13,.12,.30,.75,.65),
    (-.08,.14,.035,.20,.07,.18,.25,.16,.17,.37,-.55,.5),
    (.08,.16,.038,.19,.09,.25,.32,.15,.14,.40,.45,-.38),
]


def cohort(r, n, p):
    rate, drift, noise, burst, ect, inv, spread, short, fail, bias, dil, dys = p
    z = r.normal(size=(n, 2))
    a = np.clip(z[:, 0]+dil, -2.3, 2.45)
    b = np.clip(.29*z[:, 0]+.96*z[:, 1]+dys, -2.2, 2.6)
    ed = 145 + 32*a
    ef = .53 - .112*b
    truth = np.c_[ed, ed*(1-ef)]

    # Triaxial LV. Sweep long-axis sections through the apex.
    v = 10
    angle = (np.arange(v)*np.pi/v+r.normal(0,.075,(n,v))) % np.pi
    theta = angle-r.uniform(0,np.pi,(n,1))
    anis = r.uniform(.03,.17,(n,1))
    q = r.uniform(.26,1,(n,v))
    pad = r.random((n,v)) < (.12+bias*(np.cos(angle)**6))
    pad[np.arange(n)[:,None],r.random((n,v)).argsort(1)[:,:5]] = False
    f = 1 - short*(1-q)*r.uniform(0,1.6,(n,v))
    bad = (r.random((n,v)) < fail*(1.5-q))
    contour = bad*r.choice([-1,1],(n,v))*r.uniform(.075,.24,(n,v))
    length = 90*(ed[:,None]/145)**.28*np.exp(r.normal(0,.045,(n,1)))
    data = [angle, q]
    for j in range(2):
        if j:
            length = length*(1-.21*ef[:,None]+r.normal(0,.012,(n,1)))
            anis = anis+r.normal(0,.024,(n,1))
        radius = np.sqrt(1500*truth[:,j:j+1]/(np.pi*length))
        radial = radius/np.hypot(np.cos(theta)*np.exp(-anis),np.sin(theta)*np.exp(anis))
        sigma = .006+.021*(1-q)
        measured = length*f*np.exp(r.normal(size=(n,v))*sigma)
        area = (np.pi/2)*measured*radial*np.exp(contour+r.normal(size=(n,v))*sigma)
        data.extend([measured,area])
    views = np.stack(data,axis=-1)
    order = r.random((n,v)).argsort(1)
    pad = np.take_along_axis(pad,order,axis=1)
    views = np.take_along_axis(views,order[...,None],axis=1)
    views[pad] = 0

    # Synthetic vectorcardiographic deflections projected onto limb and chest leads.
    k = 5
    shape = (n,1,k,1)
    def g():
        return r.normal(size=shape)
    def patient():
        return r.normal(size=(n,1,1,1))
    rr = np.clip(.94+rate+.075*patient()+.024*g(),.76,1.23)
    premature = r.random(shape)<ect
    scale = np.clip(1+.15*a[:,None,None,None]+.011*patient()+.012*g()+.36*premature,.56,1.8)
    delay = .286+.037*b[:,None,None,None]+.145*(rr-.94)+.003*patient()+.003*g()+.05*premature
    t = (np.arange(192,dtype='f')-56)*.004
    u = t-np.clip(.010*g(),-.030,.030).astype('f')
    az = spread*patient()
    # I and II set the remaining limb projections by linear combinations.
    lead = np.array([[1,0,0],[.5,.866,0],[-.5,.866,0],[-.75,-.433,0],
                     [.75,-.433,0],[0,.866,0],[-.6,.1,1],[-.35,.2,1],
                     [.12,.25,1],[.65,.22,.85],[.95,.15,.5],[1,.08,.17]])
    def wave(direction, loc, width):
        vector = np.array(direction)+r.normal(0,.072,(n,3))
        x,y,zv = vector.T
        c,s = np.cos(az.ravel()),np.sin(az.ravel())
        amp = (np.c_[x*c-y*s,x*s+y*c,zv]@lead.T)[:,:,None,None]
        return amp.astype('f')*np.exp(-.5*((u-np.float32(loc))/np.float32(width))**2)
    x = (wave([.06,.12,.025],-.158+.009*patient(),.025)
         +wave([-.19,-.11,.12],-.029*scale,.009*scale)
         +wave([.87,.64,.13],0,.012*scale)
         +wave([-.25,-.22,-.69],.034*scale,.013*scale)
         +wave([.23,.20,.19],delay,.049+.004*patient())*
         np.where(r.random((n,1,1,1))<inv,-1,1).astype('f'))
    x *= np.exp(.24*patient()+.06*g()+r.normal(0,.08,(n,12,1,1))).astype('f')
    x += np.float32(drift)*np.sin(np.float32(r.uniform(0,6.28,(n,12,k,1)))+
                                   np.float32(r.uniform(1.4,4.8,shape))*t)
    x += r.standard_normal(x.shape,dtype='f')*noise
    event = r.random((n,12,k,1)) < burst
    x += np.float32(event*r.normal(0,.6,event.shape))*np.exp(-.5*((t-np.float32(
        r.uniform(-.18,.5,event.shape)))/.036)**2)
    x[r.random((n,12)) < (.015+burst*.12)] = 0
    return (x,rr[:,0,:,0],views,pad), truth
