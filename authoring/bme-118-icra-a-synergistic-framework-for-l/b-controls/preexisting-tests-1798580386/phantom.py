import numpy as np
from wbc.cosserat import CosseratRobot

# Two independent orientations and noise streams per physical challenge.
families = ['reversal','lag','occlusion','load_step','sweep','payload']
SEED = 3409701
# Fixed regression cases for lag heating, overlapping loss, moving-depth tracking and reversal.
REGRESSION = {1: 478826362, 2: 909092286, 4: 909092286, 6: 904203983}

def trial(i):
    j = i % 6
    rng = np.random.default_rng(REGRESSION.get(i, SEED) + 173*i)
    n = 18 + [80,88,68,90,100,76,84,60,92,81,94,86][i]
    w = [.048,.115,.076,.138,.09,.21][j]
    response = rng.uniform(.49,.77,9)
    if j == 1:
        response[::2], response[1::2] = .4,.8
    b = rng.uniform(.075,.245,9)
    gain = rng.uniform(.915,1.085,9)
    if j == 0:
        b[1:3], gain[4:6] = [.27,.06],[1.09,.91]
    b[::3],gain[::3] = 0,1
    plant = CosseratRobot.real(tip_load=(0,0,-w))
    def effective(e,z):
        return gain*(.45*e+.55*z)
    q = rng.uniform(-1,1,(14,9))*np.tile([8,4,4],3)
    q[:5,1::3] *= .22
    q[5:10,2::3] *= .22
    xyz = plant.shape(effective(q,np.clip(0,q-b,q+b))*.001)[:,10::10]*1000
    xyz += rng.normal(0,.105,xyz.shape)
    t = np.arange(n+1)[:,None]
    phase = rng.uniform(0,6.28,2)
    loads = .039*np.sin(t*[.073,.095]+phase)
    if j == 3:
        loads += .008*np.sign(np.cos(t*[.12,.10]+phase))
    noise = rng.normal(size=(n,3,3))*np.array([.17,.20,.33])[:,None]
    for row in range(2):
        noise[(np.arange(n)+row*([6,5,2,7,6,4][j])+i)%19 < (7 if j==2 else 3),row] = np.nan
    # Deflection of the cable guides measured relative to the relaxed sheath.
    # The calibration fixture bypasses these guides.
    memory = np.zeros(9)
    def physical(k,e,z):
        nonlocal memory
        memory = .86*memory+.14*e
        x = e-memory
        u = effective(e,z)
        u[1:3] -= .145*x[1:3]
        u[4:6] -= .145*x[4:6] + .21*np.array([-e[2], e[1]]) + x[0]*np.array([.027,-.02])
        u[7:9] -= .145*x[7:9] + .24*np.array([e[5], -e[4]]) + .11*e[1:3] + x[3]*np.array([-.025,.028])
        plant.set_loads((*loads[k],-w),(0,0,-1))
        return plant.shape(u*.001)[0]*1000

    # Smooth reference in effective cable and length coordinates.
    u = np.minimum(t[1:]/18,1)
    ramp = u*u*(3-2*u)
    a = (t[1:]-18)*[.094,.084,.081,.087,.085,.078][j]
    angle = i*2.4 - (1.15 if i == 6 else 0) + rng.uniform(-.18,.18)
    ref = np.zeros((n,9))
    for s in range(3):
        ref[:,3*s] = (ramp*(4.0*np.sin(a*1.22+s*.42)+1.1*np.cos(a*1.36+s))).ravel()
        xy = np.hstack([1.4*np.sin(a+s*.73)+.32*np.cos(a*1.7-s),1.23*np.cos(a*1.17+s*.64)])
        ref[:,3*s+1:3*s+3] = ramp*xy@np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    path = plant.shape(ref*.001)*1000
    zones = np.empty((n,2,4))
    for h in range(2):
        theta = angle+h*2.98+a[:,0]*1.85
        depth = 10+10*h+(5 if j==4 else 2)*np.sin(a[:,0]*.86+h)
        idx = depth.astype(int)
        start = path[np.arange(n),idx]
        seg = path[np.arange(n),idx+1]-start
        center = start+seg*(depth-idx)[:,None]
        normal = np.cross(seg,np.stack([np.sin(theta),-np.cos(theta),np.zeros(n)],axis=1))
        normal /= np.linalg.norm(normal,axis=1)[:,None]
        radius = 5+2*h
        gap = 9.25+2.65*np.cos(a*3.2+h*2.6)+10*(1-ramp)
        zones[:,h,:3] = center+normal*(gap+radius)
        zones[:,h,3] = radius
    axes = path[:,-1]-path[:,25]
    axes /= np.linalg.norm(axes,axis=1,keepdims=True)
    return n,w,response,b,q,xyz,noise,physical,path[:,-1],zones,axes
