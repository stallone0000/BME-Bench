import numpy as np
from scipy.ndimage import gaussian_filter1d

names = ['Recovery','Alternans','Reflection','Reposition']
switch = [[0,1,2,3,4],[0,2],[1,3],[0,4]]

def session(k):
    regime, i = divmod(k,40)
    rng = np.random.default_rng([42177839,k])
    u, normal = rng.uniform, rng.standard_normal
    t = np.arange(-32,33)
    def mode():
        h = (normal((50,1))*np.cos(u(.43,.86,(50,1))*t+u(-np.pi,np.pi,(50,1)))
             *np.exp(-.5*(t/u(5,9,(50,1)))**2))
        h[:,[0,-1]]=0
        return h/np.linalg.norm(h)
    common = mode()
    K = np.empty((2,2,50,65))
    for b in range(2):
        h = mode()+.55*common
        size = u(71,76)
        K[b,0]=size*h/np.linalg.norm(h)
        K[b,1]=(-1)**(b+i)*u(.33,.52)*K[b,0]+.46*size*mode()
    H = K.copy()
    deriv = (np.roll(K,1,-1)-np.roll(K,-1,-1))/2
    L = U = 0.
    for e,banks in enumerate(switch):
        for bank in banks:
            sl = slice(bank*10,bank*10+10)
            G = u(.68,1.32,(2,1,1,1))
            F = u(-.72,.72,(2,1,1,1))
            if i%10==0:
                G[:,0,0,0]=[.68,1.32][::(-1)**e]
                F[:,0,0,0]=[-.72,.72][::(-1)**bank]
            H[:,:,sl] = G*(K[:,:,sl]+F*deriv[:,:,sl])
        fast = regime==2 or i%5==1
        intervals = u(111,151,11) if fast else u(137,225,11)
        if i%8==0:
            intervals[[0,8]]=[108,235]
        r = np.cumsum(np.r_[u(90,135),intervals])
        n = int(np.ceil(r[-1]+u(125,159)))
        scales = np.exp(u(np.log(.38),np.log(2.59),(50,1)))
        scales[:2,0]=[.38,2.59]
        loads = normal((50,4))
        def background(length):
            x=np.arange(length)
            env=2.875+2.325*np.sin(u(.003,.028,(4,1))*x+u(0,6.28,(4,1)))
            motion=gaussian_filter1d(normal((4,length)),1.5,axis=1)
            return (scales*normal((50,length))+loads@(motion*env)
                    +u(.25,2)*normal((50,1))*np.sin(u(.005,.014)*x+u(0,6.28)))
        quiet=background(1600)
        radar=background(n)
        for center,sign in [(1280,1),(1480,-1)]:
            w=slice(center-32,center+33)
            for bank in banks:
                sl=slice(10*bank,10*bank+10)
                quiet[sl,w]+=1.2*(H[0,0,sl]+sign*H[1,0,sl])
            bad=rng.choice(50,9 if i%2 else 5,replace=False)
            quiet[bad,w]+=u(4,8)*normal((len(bad),65))
        def packet(b,c,a,p):
            j=int(c)
            h=a*(H[b,0]+p*H[b,1])
            for offset,weight in [(0,1-(c-j)),(1,c-j)]:
                start=j-32+offset
                radar[:,start:start+65]+=weight*h[:,:min(65,n-start)]
        rows=[]
        p=(-1)**e*.89 if regime==3 else u(-.65,.65)
        phase=u(-3,3)
        for m,anchor in enumerate(r):
            s=.47*np.sin(.34*m+phase)+u(-.21,.21)
            d=.55*np.cos(.43*m-phase)+u(-.28,.28)
            if regime==0:
                s+=(-1)**e*(.7*np.exp(-m/5)-.29)
            if regime==1:
                s=.5*s+(-1)**m*u(.42,.68)
                d=.6*d-(-1)**m*.36
            s,d=np.clip([s,d],-1,1)
            if m:
                delta = u(-.29,.29)
                kind = (k+e)%4
                if kind == 1:
                    delta = .289*(-1)**m
                if kind == 2:
                    delta = .23*(1 if (m//3)%2 else -1) + .18*delta
                p = np.clip(p+delta,-1,1)
            if (k+e)%4 == 3:
                p = .72*np.sin(.29*m+phase)
            A=.6*s+.3*L+.1*U
            B=.65*d+.23*U-.12*L
            c=anchor+15-5*s+2*d+4*L-3*U
            g=u(.85,1.22)
            packet(0,c,g*(1+.36*A),p)
            packet(1,c+56+12*B-5*A,.7*g*(1-.36*A),p)
            if regime==2 or u()<.52:
                packet(0,c+u(43,68),u(.32,.82),u(-1,1))
            rows.append([anchor,s,d])
            L,U=.78*L+.22*s,.61*U+.39*d
        for j in range(11 if i%2 else 7):
            a=int(r[j]+rng.integers(-8,65))
            radar[rng.choice(50,4,replace=False),a:a+41]+=u(3,6)*normal((4,41))
        yield radar,quiet,K,np.array(rows)
