import ctypes
from functools import lru_cache
from numpy.ctypeslib import ndpointer

_flow=ctypes.CDLL('/workspace/transport.so').plan
_arr=ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
_flow.argtypes=[ctypes.c_int,ndpointer(dtype=np.int32,flags='C_CONTIGUOUS'),_arr,_arr,_arr,ctypes.c_int]
_flow.restype=None

@lru_cache(None)
def evidence():
    # Recursively split the mass in each quality state.
    vals=[]
    def descend(bits,good,bad,reserve):
        t=len(bits)
        vals.append((good+bad,1/(6*2**t)))
        if t==5:return
        pos=(4,1,3,0,2)
        shift=pos[t]
        if t in (1,3) and bits[0]:shift=1-shift
        if t in (2,4) and bits[1]:shift=5-shift
        truth=(np.arange(32)>>shift)&1
        pg=reserve*np.where(truth,.97,.025)
        pb=reserve*np.where(truth,.58,.10)
        for y in (0,1):
            g=good*(pg if y else 1-pg)
            b=bad*(pb if y else 1-pb)
            loss=g*(.16 if y else .025)
            descend(bits+[y],g-loss,b+loss,reserve*(.80 if y else .98)*np.where(truth,.94,1.))
    descend([],np.full(32,.72),np.full(32,.28),1.)
    return np.stack([x for x,w in vals]),np.array([w for x,w in vals])

def partition(flags,origin):
    z=np.zeros(len(flags),int)
    for t in range(5):
        bits=flags if t<3 else origin.reshape(len(z),-1)
        cells=np.eye(2**t)[z]
        ones=cells.T@bits
        split=(ones*(cells.sum(0)[:,None]-ones)).sum(0)
        z=2*z+bits[:,split.argmax()]
    return z

def initial(mask,mass,centroid):
    return mass,False

def options(blocks,Y,q):
    h,n=Y.shape
    k=blocks[0].shape[2]
    code=partition(blocks[1],blocks[0])
    one=np.eye(32)[code]
    mass=q@one
    L,P=evidence()
    R=L/(L@mass)[:,None]
    blocks.append(one)
    scales=[.185,.12,.16,.14,.34]
    pieces=[]
    for arr,d,s in zip(blocks,[n,n,k,n,1],scales):
        A=arr.reshape(h,-1)
        pieces.append(A[:,A.max(0)!=A.min(0)]/(s*np.sqrt(d)))
    F=np.hstack(pieces)
    if F.shape[1]==0:return {1:(0.,[(Y[0].tolist(),1.)])}
    F-=q@F
    weighted=one.T*q
    target=R@(weighted@F)
    # Use a stratified set of candidates, retaining both central and
    # high-mass histories and some more distant alternatives.
    rows=[]
    penalty=np.zeros(32)
    rng=np.random.default_rng(981)
    for c in np.flatnonzero(mass):
        ix=np.flatnonzero(code==c)
        dist=F[ix]-(weighted[c]@F)/mass[c]
        d2=np.einsum('ij,ij->i',dist,dist)
        order=d2.argsort()
        penalty[c]=d2[order[0]]
        take=order[:12]
        if len(ix)>12:
            take=np.r_[take,order[12:][rng.permutation(len(ix)-12)[:7]],q[ix].argsort()[-3:]]
        rows.extend(ix[take[np.sort(np.unique(take,return_index=True)[1])]])
    start,fixed=initial(mass>0,mass,penalty)
    cell=np.ascontiguousarray(code[rows],dtype=np.int32)
    w=np.zeros(len(rows))
    groups,first=np.unique(cell,return_index=True)
    w[first]=start[groups]
    # Gram matrix of normalized prefix residuals relative to Q.
    # For cell c and history i, row y contributes R_yc (F_i - target_y).
    A=F[rows]
    C=R.T@(P[:,None]*R)
    D=R.T@(P[:,None]*np.sum(target**2,axis=1)[:,None]*R)
    T=(R[:,:,None]*R[:,None,:]*P[:,None,None]).reshape(len(R),-1).T@target
    M=(A@A.T)*C[np.ix_(cell,cell)]+D[np.ix_(cell,cell)]
    cross=np.empty((len(rows),32))
    for c in groups:
        ids=np.flatnonzero(cell==c)
        cross[ids]=A[ids]@T[c*32:c*32+32].T
    M-=cross[:,cell]+cross[:,cell].T
    # Derivative of the positive vs negative conditional log odds.
    # In preorder the two child likelihoods lie one subtree apart.
    nodes=np.flatnonzero((P<1/12)&(P>1/192))
    minus=nodes+1
    plus=nodes+np.rint(192*P[nodes]).astype(int)
    pred=R[plus]-R[minus]
    coeff=2*P[nodes]/.18**2
    forecast_cost=(pred.T@(pred*coeff[:,None]))[np.ix_(cell,cell)]
    trials=[]
    for rep,emphasis in enumerate([1.,.35,2.8,7.,4.,12.,20.,6.]):
        if rep:
            w.fill(0.)
            for c in groups:
                w[rng.choice(np.flatnonzero(cell==c))]=start[c]
        trial=np.zeros((19,len(rows)))
        _flow(len(rows),cell,M+emphasis*forecast_cost,w,trial,fixed)
        trials.append(trial)
    out=np.vstack(trials)
    menu={}
    for weights in out:
        ids=np.flatnonzero(weights)
        if not ids.size:continue
        # Evaluate each support using its own exact normalizers.
        probs=weights[ids]
        post=R[:,cell[ids]]*probs
        diff=(post/post.sum(1)[:,None])@A[ids]-target
        totals=post.sum(1)
        forecast=np.log(totals[plus]/totals[minus])
        err=np.sqrt(P@np.sum(diff**2,axis=1)+coeff@(forecast**2))
        if len(ids) not in menu or menu[len(ids)][0]>err:
            menu[len(ids)]=err,[(Y[rows[i]].tolist(),float(weights[i])) for i in ids]
    return menu

def allocate(menus):
    # One report per patient under the shared capacity.
    states={0:(0,[])}
    for menu in menus:
        new={}
        for used,(cost,path) in states.items():
            for size,(err,panel) in menu.items():
                n=used+size
                if n<=12*len(menus) and (n not in new or new[n][0]>cost+err):
                    new[n]=(cost+err,path+[panel])
        states=new
    return min(states.values(),key=lambda z:z[0])[1]
