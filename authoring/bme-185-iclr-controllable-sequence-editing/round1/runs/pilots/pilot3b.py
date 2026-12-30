"""Streaming study. Only released data cross the worker pipe."""
import numpy as np
import torch
from datetime import datetime,timedelta

REGIMES = ('washout','reverse_pulse','sparse_baseline','alternating',
           'late_crossover','high_exchange','lagged_sampling','mixed_precision',
           'clustered_visits','delayed_withdrawal')
N=144
H=4
M=24
K=48
E=3

def reference_simulate(model, history, calendar, condition, edits):
    """Independent causal replay through model.inference_edit per CONTRACT.md."""
    N, T, _ = edits.shape
    hist_t = torch.as_tensor(history, dtype=torch.float64, device=torch.device("cpu"))
    cal_t = torch.as_tensor(calendar, dtype=torch.int64, device=torch.device("cpu"))
    cond_t = torch.as_tensor(condition, dtype=torch.float64, device=torch.device("cpu"))
    edits_t = torch.as_tensor(edits, dtype=torch.float64, device=torch.device("cpu"))

    seq = hist_t.clone()
    outs = []
    nan_edit = torch.full((N, 8), float("nan"), dtype=torch.float64, device=torch.device("cpu"))
    with torch.no_grad():
        for t in range(T):
            win = seq[:, t : t + 6, :]
            x_mask = torch.isnan(win)
            x = torch.where(x_mask, torch.zeros_like(win), win)
            d_win = cal_t[:, t : t + 6, :]
            dates = {
                "year": d_win[:, :, 0],
                "month": d_win[:, :, 1],
                "day": d_win[:, :, 2],
                "time": d_win[:, :, 3],
            }
            nd = cal_t[:, t + 6 : t + 7, :]
            next_date = {
                "year": nd[:, :, 0],
                "month": nd[:, :, 1],
                "day": nd[:, :, 2],
                "time": nd[:, :, 3],
            }
            y_base, _ = model.inference_edit(
                nan_edit,
                x,
                x_mask,
                dates,
                next_date,
                cond_t[:, t, :],
                True,
                device=torch.device("cpu"),
            )
            y_new = y_base.clone()
            y_new[:, :3] = y_base[:, :3] * torch.exp(edits_t[:, t, :])
            outs.append(y_new)
            seq = torch.cat([seq, y_new.unsqueeze(1)], dim=1)
    return torch.stack(outs, dim=1).cpu().numpy().astype(np.float64, copy=False)


def assay(b,y):
    n,m=b['channel'].shape
    h=np.ones((n,8))
    i=np.arange(n)
    outlet=np.empty((n,m))
    for j in range(m):
        c=b['channel'][:,j]
        a=b['retain'][:,j]
        sample=(b['mix'][:,j]*y[i,:,c]).sum(axis=1)
        h[i,c]=a*h[i,c]+(1-a)*sample
        x=b['exchange'][:,j]
        outlet[:,j]=(1-x)*h[i,c]+x*h[i^1,c]
    return np.log(outlet)

def study(net,seed,r,probe=False):
    # One release at a time. Neither future random draws nor future data
    # arrays exist until the caller has collected the current estimates.
    rng=np.random.default_rng([seed,r,int(probe)])
    n,h,m,k,epochs=(4,2,10,8,1) if probe else (N,H,M,K,E)
    pairs=n//2
    history=np.exp(np.clip(rng.normal(0,.165,(n,6,8)),-.48,.48))
    history[:,:5][rng.random((n,5,8))<(.48 if r==2 else .24)]=np.nan
    dates=[datetime(2024,2,27) if i%2 else datetime(2025,12,29) for i in range(n)]
    cal=[]
    def advance(gaps):
        for i,dh in enumerate(rng.choice(gaps,n)):
            dates[i]+=timedelta(hours=int(dh))
        cal.append([(d.year,d.month,d.day,d.hour) for d in dates])
    for j in range(6):
        advance([2,6,12])
    L=np.zeros((n,0,0))
    Z=np.empty((n,0))
    S=np.empty((pairs,0))
    cond=np.empty((n,0,4))
    keep=np.empty((n,0,3))
    rows={}
    for e in range(epochs):
        T=(e+1)*h
        for j in range(h):
            advance(([1,2,36,48] if r==8 else [3,6,8,12,24]))
        block=rng.normal(0,.55,(n,h,4))
        block[:,:,(r+e)%4]+=(-1)**(e+r)*(.85 if r in [1,4] else .47)
        cond=np.concatenate([cond,block],axis=1)
        mask=rng.random((n,h,3))<.51
        if r in [3,9]:
            mask[:]=np.arange(h)[None,:,None]%2==e%2
        if r==9:
            mask[:,[0,-1]]=e==0
        if r==4:
            mask[:,:,(e+1)%3]=False
            mask[:,:,e%3]=True
        keep=np.concatenate([keep,mask],axis=1)
        # Stable but nonstationary correlated Gaussian innovations.
        L=np.pad(L,((0,0),(0,3*h),(0,3*h)))
        for j in range(T-h,T):
            rho=rng.uniform(.60,.76,(n,1,1)) if j else 0.
            C=np.array([[1,.39,.53],[.39,1,.23],[.53,.23,1]])
            if (r+e)%2: C[1,[0,2]]*=-1; C[[0,2],1]*=-1
            if j: L[:,3*j:3*j+3]=rho*L[:,3*j-3:3*j]
            L[:,3*j:3*j+3,3*j:3*j+3]=rng.uniform(.070,.081,(n,1,1))*np.sqrt(1-rho**2)*np.linalg.cholesky(C)
        Z=np.concatenate([Z,rng.normal(size=(n,3*h))],axis=1)
        u=(L@Z[...,None]).reshape(n,T,3)
        calendar=np.array(cal,dtype=np.int64).transpose(1,0,2).copy()
        y=reference_simulate(net,history,calendar,cond,u)
        alt=reference_simulate(net,history,calendar,cond,u*keep)
        assert abs(u).max()<.55 and min(y.min(),alt.min())>.2 and max(y.max(),alt.max())<4
        # Two matched output ports. Pool composition varies by lane.
        ch=np.empty((pairs,m),dtype=np.int64)
        mix=np.zeros((n,m,T))
        for j in range(m):
            visit=T-h+j*h//m
            if j%6<3:
                c=j%6
            elif j%6==3:
                c=rng.integers(3,size=pairs)
            else:
                c=rng.integers(3,8,size=pairs)
            ch[:,j]=c
            other=rng.integers(max(0,visit-(4 if r==6 else 2)),visit+1,size=n)
            f=rng.uniform(.22,.54,n)
            mix[np.arange(n),j,other]=f
            mix[:,j,visit]+=1-f
        retain=rng.uniform(.08,.30,(n,m))
        if (r==0 and e==1) or (r==6 and e==2): retain+=.12
        exchange=rng.uniform(.07,.23,(pairs,m))
        if r==5 and e!=1: exchange+=.085
        sigma=rng.uniform(.0055,.0085,(n,m))
        if r==7: sigma=rng.uniform(.004,.010,(n,m))
        bias=np.zeros((pairs,2*m,T//h*k))
        slope=np.zeros_like(bias)
        # Four signed trims per bridge. Each loading reused across ports.
        for p in range(pairs):
            order=rng.permutation(k//4)
            for g in range(k//4):
                if g%6==0:
                    anchors=np.flatnonzero(np.tile(ch[p],2)>=3)
                    bus=rng.choice(anchors,min(6,len(anchors)),replace=False)
                    ref=rng.choice([-1.,1.],size=(len(bus),4))
                amp=(.022 if order[g]<round(.83*(k//4)) else .0045)
                for l in range(4):
                    col=e*k+4*g+l
                    ix=rng.choice(2*m,5,replace=False)
                    bias[p,ix,col]=amp*rng.uniform(.76,1.24,5)*rng.choice([-1,1],5)
                    slope[p,ix,col]=amp*rng.uniform(-1.3,1.3,5)
                if amp>.01:
                    bias[p,bus,4*g+e*k:4*g+e*k+4]+=.028*ref
            if e:
                ix=rng.integers(0,k,2*m)+(e-1)*k
                bias[p,np.arange(2*m),ix]=rng.choice([-.009,.009],2*m)
        signs=np.where(np.argsort(rng.random((pairs,k//4,4)),axis=2)<2,1.,-1.)
        S=np.concatenate([S,signs.reshape(pairs,k)],axis=1)
        for key,v in dict(mix=mix,channel=ch.repeat(2,0),retain=retain,exchange=exchange.repeat(2,0),
                          sigma=sigma,bias=bias.reshape(n,m,-1),slope=slope.reshape(n,m,-1)).items():
            if e:
                old=rows[key]
                if v.ndim==3: old=np.pad(old,((0,0),(0,0),(0,v.shape[2]-old.shape[2])))
                v=np.concatenate([old,v],axis=1)
            rows[key]=v
        b=dict(history=history,calendar=calendar,condition=cond,keep=keep,factor=L,**rows)
        l=assay(b,y)
        offset=((b['bias']+l[...,None]*b['slope'])@S.repeat(2,0)[...,None])[...,0]
        current=l[:,-m:]+offset[:,-m:]+rng.normal(size=(n,m))*sigma
        readings=np.concatenate([readings,current],axis=1) if e else current
        b['log_reading']=readings
        yield b,(u,y,alt,offset)
