"""Closed loop, SI only at the rod boundary."""
import numpy as np
from wbc.cosserat import CosseratRobot
from wbc.runtime import Frame, RATE, LIMIT, Firmware

SEED = 312181
families = ['slow_servo','reversal','axial_wave','heavy_load','blind_arc','cross_sweep']
# Repeat the high-lag, high-work and maximum-stroke qualification traces.
STRESS = {0:8709023, 1:8709023, 7:8709023}
REPLAY = {**STRESS,9:768012,11:793921016,12:533446587-713,13:326931355-7*713}
regime = [0,1,2,3,4,5,0,1,1,3,4,5,5,0]
cables = [1,2,4,5,7,8]

def route(e,z,m,g,b,drag):
    z = np.clip(z,e-b,e+b)
    m = .86*m+.14*e
    x = e-m
    q = g*(.45*e+.55*z)
    q[cables] -= .145*x[cables]
    q[4:6] -= .21*np.array([-e[2],e[1]])+x[0]*np.array([.027,-.020])
    q[7:] += .24*np.array([-e[5],e[4]])-.11*e[1:3]-x[3]*np.array([-.025,.028])
    q[:6] -= (np.clip(drag[:,[2,0,1]],-3,3)*[.12,.035,.035]).ravel()
    return q,z,m

def gap(p,centers):
    v = np.diff(p,axis=0)
    h = centers[:,None,:]-p[:-1]
    t = np.clip((v*h).sum(-1)/(v*v).sum(-1),0,1)
    return np.linalg.norm(h-v*t[:,:,None],axis=-1).min(1)

def unit(x):
    return x/np.linalg.norm(x)

def simulate(i,exchange):
    rng = np.random.default_rng(REPLAY.get(i,SEED)+713*i)
    j = regime[i]
    n = 18+[54,62,58,66,72,64][j]
    w = .21 if j==3 else rng.uniform(.04,.17)
    r = CosseratRobot.real(tip_load=(0,0,-w))
    fw = Firmware()
    g,b = np.ones(9),np.zeros(9)
    g[cables] = rng.uniform(.91,1.09,6)
    b[cables] = rng.uniform(.06,.27,6)
    if j==1: b[cables] = [.27,.06,.24,.26,.16,.22]
    response = rng.uniform(.4,.8,9)
    if j==0: response[::2] = .4
    else: response[::4] = .8
    if i not in STRESS:
        response = .8-.78*(.8-response)
    bench = rng.uniform(-1,1,(14,9))*np.tile([7,4,4],3)
    u = g*(.45*bench+.55*np.clip(0,bench-b,bench+b))
    xyz = r.shape(u*.001)[:,10::10]*1000+rng.normal(0,.105,(14,3,3))
    phase = rng.uniform(0,2*np.pi,4)
    def solve(q,k):
        a = .11*k+phase[1]
        force = (.012 if j==4 else .018)*np.array([np.cos(a),np.sin(1.3*a)])+.004*(-1)**(k//19)
        r.set_loads((*force,-w),(0,0,-1))
        return r.shape(q*.001)[0]*1000
    p = solve(np.zeros(9),0)
    c = e = z = m = old = prev = spool = np.zeros(9)
    T = D = W = core = np.zeros(2)
    drag = rest = np.zeros((2,3))
    scores = []
    peaks = np.zeros(7)
    peaks[4] = -np.inf
    for k in range(n):
        t = k-18
        speed = (.159 if j==1 else .137) if i in STRESS else (.148 if j==1 else .133)
        a = phase[0]+speed*t+.14*np.sin(.094*t+phase[3])
        scale = min(1,(k+1)/15)
        scale = scale**2*(3-2*scale)
        L = (4.4 if j==2 else 3.65)*np.sin(.119*t+phase[1])
        y = np.sin(a)*(1.24 if j==1 else 1.42)
        x = 1.48*np.cos(a)
        target = scale*np.array([L,x,y,-.4*L,.53*y,-.46*x,.67*L,-.56*x,.62*y])
        ref = solve(target,0)
        axis = unit(ref[30]-ref[25])
        centers = []
        for h in range(2):
            v = .065*k+phase[2]+h*np.pi
            s = int(16+(5 if j==5 else 2)*np.sin(v))
            normal = unit(np.cross(ref[s+1]-ref[s-1],[np.cos(v),np.sin(v),0]))
            centers.append(ref[s]+(16.4+.55*np.sin(v*2))*normal)
        centers = np.array(centers)
        zones = np.c_[centers,gap(ref,centers)-9.15-.6*np.cos([v,v+np.pi])]
        angle = phase[3]+np.array([.143,-.116])*t
        drift = np.column_stack([.76*np.cos(angle),.76*np.sin(angle),.52*np.cos(1.3*angle)])
        sleeves = ref[[10,20]] + scale*drift
        marks = p[10::10]+rng.normal(size=(3,3))*np.array([[.17],[.20],[.33]])
        if k%13<4: marks[0] = np.nan
        if k%17<5: marks[1] = np.nan
        if j==4 and k%18<8: marks[:2] = np.nan
        f = Frame(k,c,e,response,w,marks,fw.predict(e),np.tile(ref[-1],(14,1)),np.tile(zones,(14,1,1)),bench,xyz,axis,sleeves)
        B,drive,trim = exchange(f)
        if not np.allclose(drive,fw.drive(f,B),rtol=0,atol=1e-10): raise ValueError("firmware mismatch")
        d = drive+trim
        # The current packet will be admitted on the next update only.
        spool = .52*spool+.48*c
        c = c+d
        peaks[:3] = np.maximum(peaks[:3],[max(abs(trim)/(1.02*RATE)),max(abs(d)/(.76*RATE)),max(abs(c)/(.87*LIMIT))])
        peaks[6] = max(peaks[6], max(abs(c)-.87*LIMIT), max(abs(d)-.76*RATE))
        if np.any(abs(c)>LIMIT+1e-7) or np.any(abs(d)>RATE+1e-7) or np.any(abs(trim)>1.02*RATE+1e-7):
            raise ValueError('actuation')
        e = e+response*(spool-e)
        q,z,m = route(e,z,m,g,b,drag)
        # Axial take-up in the sheath from stored heat and persistent swelling.
        q[[0,3]] -= .62*T + .006*np.minimum(D,80)
        post = solve(q,k+1)
        drag = post[[10,20]]-sleeves-rest
        rest = rest+.16*drag
        loss = np.sum(drag**2,axis=1)
        W = W+loss
        G = gap(post,centers)-zones[:,3]
        core = .71*core+.29*(np.exp((8-np.maximum(0,G))/3)+.105*loss)
        T = .80*T+.02*T[::-1]+.18*core
        D = D+(np.maximum(0,T-.55)/.45)**2
        peaks[3] = max(peaks[3],D.max())
        peaks[4] = max(peaks[4],-(G-.035*D).min())
        peaks[5] = max(peaks[5],W.max())
        if k>=18:
            scores.append([np.sum((B[1:]-p[1:])**2)/30,np.sum((post[-1]-ref[-1])**2),
                loss.mean(),np.mean(((d-2*prev+old)/RATE)**2),np.mean(T*T),
                900*np.sum((unit(post[30]-post[25])-axis)**2)])
        p,old,prev = post,prev,d
    return np.array(scores),peaks
