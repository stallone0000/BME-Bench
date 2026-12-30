"""Independent center-sampled HU simulator. Truth stays in the grader."""
import numpy as np
from scipy.special import ndtr

names = ['oblique','thick','endpoints','lateral','successive','steps',
         'duplicates','dropout','bands','streak','small','combined']
bands = [(.63,.82,3.2,74),(.73,.92,3.8,61),(.76,.95,3.7,50),(.84,1.1,4.1,66)]
Y,X = np.mgrid[:120,:144]+.5

def generate(r,k):
    rng=np.random.default_rng([902735,r,k])
    u,n=rng.uniform,rng.normal
    p,b,s,h=bands[k//2]
    p+=u(-.02,.02)
    b+=u(-.03,.03)
    d=4. if r==1 else u(1,3)
    shift=n(0,.46,(18,2))
    for z in (4,9,14):
        shift[z:]+=u(-1,1,2)*(3 if r in (5,11) else 1.6)
    shift-=shift.mean(0)
    base=np.array([(25,24),(70,24),(115,24),(27,90),(72,90),(117,90),(46,56),(95,55)],float)+u(-4,4,(8,2))
    lengths=list(rng.integers(5,10,6))+[18,18]
    if r in (10,11): lengths[0:2]=[3,4]
    start=[rng.integers(19-L) for L in lengths]
    start[2:4]=[0,18-lengths[3]]
    if r in (4,11):
        first=min(2,18-sum(lengths[:2]))
        start[:2]=[first,first+lengths[0]]
        base[1]=base[0]+[1,0]
    if r in (3,11):
        base[5]=base[4]+[10.6/p,1]
        start[4:6]=[5,5]
    sections=[[] for _ in range(18)]
    truth={}
    for j,(c,L,z0) in enumerate(zip(base,lengths,start)):
        vessel=j>=6
        speed=u(-1,1,2)*(.85 if r==0 else .38)
        if r in (3,11) and j in (4,5): speed=np.array([.1,.14])
        phase=u(-.24,.24)
        theta=u(-1.5,1.5)
        co,si=np.cos(theta),np.sin(theta)
        axes=u(8.8,10.9,2)/(2*p)
        if r==10 and j==0: axes*=.73
        amp=h+u(-4,4)
        if not vessel: truth[j]={}
        for i in range(L):
            z=z0+i
            t=i-(L-1)/2+phase
            f=1 if vessel else np.sqrt(1-(2*t/L)**2)
            cx,cy=c+speed*t+shift[z]
            a,g=axes*f*(1+u(-.009,.009,2))
            w,v=np.hypot(a*co,g*si),np.hypot(a*si,g*co)
            if not vessel: truth[j][z]=np.array([cx-w,cy-v,cx+w,cy+v])
            sections[z].append((cx,cy,a,g,co,si,w,v,amp*(.78+.22*f),i in (0,L-1)))
    frames={}
    for z,objects in enumerate(sections):
        hu=38+1.6*np.sin(X/12+Y/17+z*.1)+.9*np.cos(Y/5-X/9)
        for pos in (X[:1],Y[:,:1]):
            hu+=(5 if r in (8,11) else 3)*np.sin(pos*2*np.pi/u(7,20)+u(0,7))+n(0,.8,pos.shape)
        if r in (9,11): hu+=1.8*np.sin(.25*X+.35*Y+z)
        signal=np.zeros_like(hu)
        props=[]
        for cx,cy,a,g,co,si,w,v,amp,end in objects:
            ix=np.s_[max(0,int(cy)-16):int(cy)+17,max(0,int(cx)-16):int(cx)+17]
            x,y=X[ix]-cx,Y[ix]-cy
            radius=np.hypot((co*x+si*y)/a,(co*y-si*x)/g)
            signal[ix]=np.maximum(signal[ix],amp*ndtr((1-radius)*np.sqrt(w*v)/b))
            if not end and u()<(.24 if r in (7,11) else .06): continue
            for _ in range(1+int(u()<.5)+2*(r==6)):
                props.append([cx+n(0,.83),cy+n(0,.83),2*w*u(.78,1.23),2*v*u(.78,1.23),u(.45,.99)])
        for _ in range(5):
            props.append([u(2,142),u(2,118),u(4,15),u(4,15),u(.05,.71)])
        rng.shuffle(props)
        frames['h%d'%z]=np.clip(hu+signal+n(0,s,hu.shape),-200,300).astype('f')
        frames['q%d'%z]=np.array(props,dtype='f')
    return truth,(p,p,d),b,frames
