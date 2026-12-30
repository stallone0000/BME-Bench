import numpy as np

LIMIT = np.array([[.0163,.00208,.00084,.00074,.0134,.548],
                  [.0193,.0025,.001155,.00092,.0181,.555]])
LABELS = 'Kernel Fields Sensitivity Delivery Target Burden'.split()


def evaluate(c,A,B,commands,z,d,e):
    b,h,w = c['shape']
    F,R = c['fractions'],c['rx']
    u = R/F
    masks = [c['region']==k for k in range(4)]
    cc = c['cc']
    errors = []
    def check(ok,label):
        if not np.all(ok):
            errors.append(label)
    eps = 1e-7
    check((commands>=0)&(commands<=c['cap']), 'cap')
    check(commands.max(axis=1)>0,'empty')
    q = commands.reshape(F,b,h,w)/u
    sweep = np.maximum(0,np.diff(q,axis=-1,prepend=0.)).sum(-1)
    check(sweep<=c['windows'][:,:,None]+eps,'sweep')
    check(e>=-eps,'negative')
    for path,y in [('full',d),('model',e)]:
        check(y<=1.28+eps,path+' fraction')
        avg = y.mean(0)
        check(avg<=c['max_gy'][c['region']]/R+eps,path+' maximum')
        for k,mask in enumerate(masks[1:3]):
            vol = cc[mask]
            check(np.average(avg[mask],weights=vol)<=c['mean_gy'][k]/R+eps,path+' mean '+str(k+1))
            a = c['ab'][k]
            L = (y[:,mask]*(a+u*y[:,mask])).mean(0)/(a+u)
            order = np.argsort(-L)
            cut = .1*vol.sum()
            portion = np.diff(np.minimum(cut,np.r_[0.,vol[order].cumsum()]))
            check(portion@L[order]/cut<=c['hot'][k]+eps,path+' hot '+str(k+1))
    target = d[:,masks[0]]
    D = target.mean(0)
    check(D>=.90,'minimum')
    check(20*(D>=.95).sum()>=19*len(D),'coverage')
    y,s = np.meshgrid(np.linspace(-1,1,h),np.linspace(-1,1,w),indexing='ij')
    profiles = np.stack([np.ones_like(y),np.exp(-1.8*(s*s+y*y)),s,y])
    P = np.kron(np.eye(b),profiles.reshape(4,-1).T)
    blocks = []
    for mask in masks:
        v = cc*mask
        blocks.append(v[:,None]*np.column_stack([np.ones(len(v)),c['xyz']-np.average(c['xyz'],axis=0,weights=v)]))
    G = np.hstack(blocks)
    for bank in P,G:
        bank /= np.linalg.norm(bank,axis=0)
    Z = (z.reshape(F,1,b,h*w)*np.eye(b)[None,:,:,None]).reshape(F*b,-1).T/u
    E = A-B
    def ratio(err,base):
        denom = np.linalg.norm(base)
        if denom==0:
            errors.append('zero denominator')
            return None
        return float(np.linalg.norm(err)/denom)
    check(d.max(axis=1)>0,'zero dose')
    mse = lambda x: np.mean(x*x)
    score = [ratio(E,A),ratio(E@P,A@P),ratio(E.T@G,A.T@G),ratio(E@Z,A@Z),
             np.sqrt(mse(D-1)+.05*target.var(1).mean()+.002*mse(target-1)),
             np.sqrt(sum(v*mse(d[:,mask]) for v,mask in zip([.40,.32,.28],masks[1:]))
                     +1.2*mse(np.diff(q,axis=3))+.8*mse(np.diff(q,axis=2)))]
    errors.extend(key for key,val,lim in zip(LABELS,score,LIMIT[1]) if val is not None and val>lim)
    return dict(zip(LABELS,score)),errors
