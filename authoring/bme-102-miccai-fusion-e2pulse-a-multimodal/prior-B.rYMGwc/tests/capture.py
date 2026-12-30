import numpy as np
from scipy.ndimage import gaussian_filter1d

N=960
T=np.arange(N)
# cycle length, respiratory modulation, alternans, event noise, optical noise,
# channels per burst, common dropout duration, typical clock excursion
REGIMES = {
 'rest':(54,.04,0,.021,.056,3,4,2),
 'slow':(61,.05,.03,.022,.052,3,5,3),
 'rapid':(40,.03,.04,.017,.043,3,4,3),
 'breathing':(53,.14,.025,.021,.052,3,5,3),
 'alternating':(46,.03,.09,.019,.05,3,5,3),
 'wrist_motion':(50,.06,.04,.031,.045,4,5,3),
 'face_shadow':(49,.04,.05,.016,.087,4,5,3),
 'reversal':(48,.05,.04,.021,.052,3,5,5),
 'interrupted_rise':(52,.04,.03,.019,.05,3,8,3),
 'lost_notch':(49,.06,.03,.019,.049,3,9,3),
 'drifting':(47,.07,.05,.022,.055,4,5,4),
 'mixed':(43,.09,.07,.023,.059,4,6,4)}
def pulse(g,period,resp,alt):
    center=g.uniform(-period,0)-period
    y=np.zeros(N)
    beats=[]
    phase=g.uniform(0,6)
    left=g.uniform(3.7,5.4)
    right=g.uniform(5,8)
    delay=g.uniform(13,18)
    shoulder=g.uniform(.10,.34)
    broad=g.uniform(.06,.5)
    while center<N+period:
        beats.append(round(center))
        x=T-center
        width=left*g.uniform(.97,1.03)
        hump=lambda mu,s:np.exp(-.5*((x-mu)/s)**2)
        wave=hump(0,np.where(x<0,width,right))+broad*hump(7,10)+shoulder*hump(delay,3.5)
        y+=wave*(1+alt*(-1)**len(beats)+.045*np.cos(center/45+phase))
        center+=period*(1+resp*np.sin(center/42+phase)+g.normal(0,.014))
    y+=.025*np.sin(T/43+phase)
    return (y-y.mean())/y.std(),np.array(beats[2:-2])

def record(name,seed):
    g=np.random.default_rng(seed)
    period,resp,alt,se,sr,count,gap,extent=REGIMES[name]
    y,beats=pulse(g,period,resp,alt)
    E=np.diff(y,prepend=y[0])
    R=gaussian_filter1d(y,2.6,mode='nearest',radius=10)
    D=g.uniform(-extent,extent,5)
    if name=='reversal':
        D=np.array([-5.,3.,-4.,4.,-5.])*g.choice([-1,1])
    if name=='drifting':
        D=np.linspace(-4,4,5)+g.uniform(-.7,.7,5)
    face=T[::2]
    optical=np.interp(face+np.interp(face,np.linspace(0,N-2,5),D),T,R)
    anchors=g.choice(beats,5,replace=False)+{'lost_notch':11,'interrupted_rise':-4}.get(name,g.choice([-5,-3,0,4,10,13],5))
    gap += 5
    data={}
    for tag,clock,clean,sd in [('e',T,E,se),('r',face,optical,sr)]:
        n=len(clock)
        pulse_gain=g.uniform(.75,1.35,12)*np.tile([1,-1] if tag=='e' else [.55,1.65,.34],6 if tag=='e' else 4)
        basis=np.c_[pulse_gain,np.ones(12),np.linspace(-1,1,12)]
        motion=gaussian_filter1d(g.normal(size=(n,2)),4,axis=0)*2
        motion[:,0]+=np.sin(clock/7+g.uniform(0,6))
        scale=sd*g.uniform(.72,1.22,12)*(1+.21*np.sin(clock[:,None]/80))
        obs=np.c_[clean,motion]@basis.T+scale*g.normal(size=(n,12))
        for j in range(25):
            start=g.integers(0,n-20)
            length=g.integers(5,20)
            channels=g.choice(12,count,replace=False)
            gain=pulse_gain[channels] if j%2 else g.normal(size=count)
            obs[start:start+length,channels]+=np.outer(np.hanning(length)*sd*g.normal(0,16),gain)
        valid=g.random(obs.shape)>.025
        for anchor in anchors:
            valid[(clock>=anchor-gap//2-g.integers(0,3))&(clock<anchor+(gap+1)//2+g.integers(0,3))]=False
        if tag=='e':
            obs=np.rint(512*obs)/512
        obs[~valid]=0.
        for key,v in zip(('value','basis','sd','valid'),(obs,basis,scale,valid)):
            data[tag+'_'+key]=v
    return data,(y,E,R,D)

SEEDS = {
    'rest': [62459, 62355, 62341, 62311, 62331],
    'slow': [62725, 62691, 62830, 62681, 62632],
    'rapid': [63104, 62968, 63042, 63023, 63159],
    'breathing': [63291, 63303, 63220, 63414, 63208],
    'alternating': [63507, 63708, 63518, 63550, 63639],
    'wrist_motion': [64015, 64055, 63820, 63914, 63946],
    'face_shadow': [64247, 64238, 64112, 64279, 64327],
    'reversal': [64464, 64535, 64580, 64447, 64405],
    'interrupted_rise': [64744, 64800, 64835, 64816, 64929],
    'lost_notch': [65081, 65010, 65165, 65148, 65203],
    'drifting': [65350, 65310, 65431, 65460, 65406],
    'mixed': [65689, 65797, 65723, 65716, 65734],
}
