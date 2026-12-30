import numpy as np
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter

names='thin thick oblique taper inferior superior motion streak duplicate dropout adjacent succession'.split()
Y,X=np.mgrid[:120,:144]+.5

def build(r,v):
    rng=np.random.default_rng([87254163,r,v])
    u,n=rng.uniform,rng.normal
    # Cross each challenge with four paired acquisition strata.
    p,blur,noise,contrast=[
        (.63,.82,3.2,74),
        (.73,.92,3.8,61),
        (.76,.95,3.7,50),
        (.84,1.10,4.1,66),
    ][v//2]
    p+=u(-.02,.02)
    blur+=u(-.03,.03)
    d=[1.,4.,2.,2.5,1.5,3.,2.,2.,1.,3.,2.,2.][r]
    planes=[[] for _ in range(18)]
    for j,(x,y) in enumerate([(28,28),(70,29),(113,29),(29,87),(72,86),(113,87),(51,57),(95,58)]):
        L=int(rng.integers(5,10))
        if r==3 and j<2: L=3+j
        z0=int(rng.integers(19-L))
        if r==4 and j%2==0: z0=0
        if r==5 and j%2: z0=18-L
        if r in (10,11) and j<2:
            x,y,L,z0=36,28,7,2
            if j==1:
                if r==10: x+=13.2
                else: x+=2; z0+=7
        if j>=6: L,z0=18,0
        center=np.array([144-x,120-y])+u(-1,1,2)
        slope=u(-.75,.75,2) if r==2 else u(-.23,.23,2)
        axes=u(7.3,10.2,2)/(2*p)
        if r==10 and j<2: axes[:]=6.3
        angle=u(-.75,.75)
        c,s=np.cos(angle),np.sin(angle)
        phase=u(-.24,.24)
        amp=contrast+u(-4,4)
        for i in range(L):
            t=i-(L-1)/2+phase
            f=1 if j>=6 else np.sqrt(1-(2*t/L)**2)
            a,b=axes*f*u(.989,1.011,2)
            ex,ey=np.hypot(a*c,b*s),np.hypot(a*s,b*c)
            planes[z0+i].append((j,center+t*slope,a,b,c,s,ex,ey,amp*(.78+.22*f),0<i<L-1))
    truth=[]; frames=[]
    for z,objects in enumerate(planes):
        move=n(0,.25,2)
        if 5<=z<13: move+=[-1.25,.9]
        if r==6 and z%3==1: move+=[-1.9,1.35]
        bg=42-.02*X+.015*Y+gaussian_filter(n(size=X.shape),1.6)*3
        for grid in (Y[:,0:1],X[0:1]):
            bg+=u(4,7)*np.sin(2*np.pi*grid/u(7,20)+u(0,6.28))+n(0,1.5,grid.shape)
        if r==7: bg+=1.6*np.sin((X+.6*Y)*.39+z)
        signal=np.zeros_like(bg); prop=[]
        for j,ctr,a,b,c,s,ex,ey,amp,inside in objects:
            x,y=ctr+move
            roi=np.s_[max(0,int(y)-16):int(y)+17,max(0,int(x)-16):int(x)+17]
            h,l=X[roi]-x,Y[roi]-y
            radius=np.hypot((c*h+s*l)/a,(c*l-s*h)/b)
            signal[roi]=np.maximum(signal[roi],amp*ndtr((1-radius)*np.sqrt(ex*ey)/blur))
            if j<6: truth.append([j+1,z,x-ex,y-ey,x+ex,y+ey])
            if r==9 and j<6 and inside and u()<.19: continue
            for _ in range(1+int(u()<(.94 if r==8 else .32))):
                prop.append([x+n(0,.75),y+n(0,.75),2*ex*u(.86,1.16),2*ey*u(.86,1.16),u(.57,.98)])
        for _ in range(3):
            prop.append([u(1,143),u(1,119),u(5,16),u(5,16),u(.08,.62)])
        rng.shuffle(prop)
        hu=np.clip(bg+signal+n(0,noise,bg.shape),-200,300)
        frames.append((z,hu.astype('f'),np.asarray(prop,'f')))
    return np.array(truth),(frames,(p,p,d),blur)

