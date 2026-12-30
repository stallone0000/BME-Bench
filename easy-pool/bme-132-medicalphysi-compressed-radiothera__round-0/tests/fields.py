import numpy as np



def generate(i):
    group, side = divmod(i, 2)
    rng = np.random.default_rng(82139 + i * 317)
    b,h,w = [(4,5,6),(4,6,5),(5,5,5),(4,4,7),(5,6,5),(5,5,8)][group]
    count = 980 if i==11 else 480 + 24*i
    labels = rng.permutation(np.repeat(np.arange(4), [count//4,count//6,count//6,count-count//4-2*(count//6)]))
    direction = rng.normal(size=(count,3))
    direction /= np.linalg.norm(direction,axis=1)[:,None]
    xyz = direction * rng.random((count,1))**(1/3)
    xyz[labels==0] *= [11,8,5] if group==3 else [9,9,8]
    xyz[labels==1] = xyz[labels==1]*[6,7,6] + ([4,4,15] if group==1 else [22-2*side,4,3])
    xyz[labels==2] = xyz[labels==2]*[8,6,8] + [-6,-23+side,-3]
    tissue = labels==3
    xyz[tissue] = direction[tissue]*rng.uniform(16,29,(sum(tissue),1))
    xyz[tissue,2] *= .46
    cc = .12*rng.lognormal(0,.68 if group==4 else .26,count)
    F = [5,15,25,30,8,20][group]
    u = [2.,2.4,1.8,2.1,3.,2.2][group] + .1*side
    R = F*u
    case = dict(shape=(b,h,w),region=labels,xyz=xyz,cc=cc,fractions=F,rx=R,
                cap=1.6*u,max_gy=R*np.array([1.14,.94,.94,1.08]),
                mean_gy=R*np.array([.53,.48]),rank=6+group+side,threshold_perc=3.08+.14*side)
    Y,X = np.indices((h,w)).reshape(2,-1)
    Y,X = (Y-(h-1)/2)*5,(X-(w-1)/2)*5
    blocks = []
    for j in range(b):
        angle = np.pi*(j+.23*side)/b + rng.uniform(-.07,.07)
        tilt = (.45 if group==2 else .09)*np.cos(j*2.1)
        axis = np.array([np.cos(angle),np.sin(angle),0])
        ray = np.array([-axis[1]*np.cos(tilt),axis[0]*np.cos(tilt),np.sin(tilt)])
        x,y,z = np.stack([axis,np.cross(axis,ray),ray])@xyz.T
        r2 = (x[:,None]-X)**2 + (y[:,None]-Y)**2
        sigma = 3.25 + .17*np.sin(j+i)
        core = np.exp(-.5*r2/sigma**2)
        scatter = .006*np.exp(-r2/620) + .0014
        blocks.append((core+scatter)*np.exp(-.004*z[:,None])*rng.uniform(.9,1.1,len(X)))
    return case, np.hstack(blocks)*(2.35/b)
