import numpy as np

paths = ['orbit', 'crossing', 'depth', 'reversal', 'occlusion', 'corridor']
families = [path+'_'+rotation for path in paths for rotation in ('ccw','cw')]

def scenario(i):
    j = i//2
    rng = np.random.default_rng(735019 + 391*i)
    n = 18 + [60,88,76,96,83,69,100,77,92,84,90,98][i]
    weight = [.045,.19,.115,.21,.065,.14][j]
    rate = rng.uniform(.4,.8,9)
    rate[i%9] = .4 if i%2 else .8
    gain = rng.uniform(.91,1.09,9)
    b = rng.uniform(.06,.27,9)
    b[1] = .27 if i%2 else .06
    gain[2] = .91 if i%2 else 1.09
    gain[::3], b[::3] = 1,0
    q = rng.uniform(-1,1,(14,9))*np.tile([7,4,4],3)
    q[:5,1::3] *= .25
    q[-5:,2::3] *= .25
    noise = rng.normal(size=(14,3,3))*.105
    live = rng.normal(size=(n,3,3))*np.array([.17,.20,.33])[None,:,None]
    for k in range(n):
        if (k+i)%19 < 5: live[k,0] = np.nan
        if (k+3*i)%23 < 6: live[k,1] = np.nan
    if j == 4: live[32:41,:2] = live[71:78,:2] = np.nan
    s = np.arange(n+1)
    load = np.column_stack([.028*np.sin(.108*s+i),.024*np.cos(.13*s-i)])
    load[s>n//2, i%2] += .019*(-1)**i
    t = np.arange(n)-17
    ramp = np.clip((t+18)/18,0,1)
    ramp = ramp*ramp*(3-2*ramp)
    u = np.maximum(t,0)*[.102,.096,.083,.097,.115,.105][j]
    if j == 3: u = u - 1.85*np.maximum(u-3.4,0)
    x = [30,30,22,28,26,32][j]*np.cos(u)
    y = [24,15,25,19,23,21][j]*np.sin((2 if j==1 else 1)*u)
    z = (10 if j==2 else 5)*np.sin(1.3*u+.6)-3
    angle = i*2.38
    a,h = np.cos(angle),np.sin(angle)
    goals = np.column_stack([a*x-h*y,h*x+a*y,z])*ramp[:,None]+[0,0,150]
    zones = np.zeros((n,2,4))
    for m,frac in enumerate([.43,.73]):
        phi = angle + (-1)**i * (0.18 + .004*j)*t + m*1.15
        offset = 10.5 + m + 2.1*np.sin(.23*t+m+i)
        zones[:,m,:3] = goals*frac
        zones[:,m,:2] *= frac**.65
        zones[:,m,:2] += offset[:,None]*np.column_stack([np.cos(phi),np.sin(phi)])
        zones[:,m,3] = (7+m)*ramp
    return n,weight,rate,gain,b,q,noise,live,load,goals,zones
