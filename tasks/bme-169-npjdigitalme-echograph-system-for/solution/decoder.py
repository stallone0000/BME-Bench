"""Discrete posterior approximation with simultaneous local and document balancing."""
import ctypes, json
from pathlib import Path
from functools import lru_cache
from itertools import product
from collections import Counter
import numpy as np
from rewards import weight, signatures
from reader import materialize
from utils import tokenize

K = 16


class Lattice:
    def __init__(self, s, penalty):
        tokens = tokenize(s['text'])
        gold = signatures(materialize(s))
        self.mass = sum(weight(x)*c for x,c in gold.items())
        self.rows, feat, self.value, energy = [], [], [], []
        dictionary, scale = {}, []
        # Each column represents an observable, including repeated units.
        def column(key, w):
            if key not in dictionary:
                dictionary[key] = len(dictionary)
                scale.append(w)
            return dictionary[key]
        g = len(s['groups'])
        def text(a):
            return ' '.join(tokens[a[0]:a[1]+1]).lower()
        roots = [(r[2], text(r)) for r in s['roots']]
        ref = tokenize(s['reference'])
        approved = Counter((d,label,' '.join(ref[l:r+1]).lower(),kind)
                           for l,r,label,kind,d in s['gold'])
        options = []
        for port, alts, optional in zip(s['ports'],s['groups'],s['optional']):
            entries = []
            for j, a in enumerate(alts):
                dst = a[4]
                tag = (a[2],text(a),a[3])
                span = column(('n',*a[:3]), .5/g)
                arc = column(('r',*a[:2],a[3],dst), .5/g)
                entries.append((j,(port,dst),tag,span,arc,np.add(a[5],a[6])))
            if optional:
                entries.append((-1,None,None,None,None,None))
            options.append(entries)
        for row in product(*options):
            selected = [v for v in row if v[0]!=-1]
            if len(set(v[1] for v in selected)) != len(selected):
                continue
            cols, inc, z = [], [[],[]], np.zeros(3)
            for _, (_,dst), tag, span, arc, cost in selected:
                cols.extend((span, arc))
                inc[dst].append(tag)
                z += cost
            units = [(*roots[i],tuple(sorted(inc[i]))) for i in range(2)]
            for u in units:
                cols.append(column(('u',u), .12*weight(u)/self.mass))
            score = sum(weight(u)*count for u,count in (Counter(units)&gold).items())
            review = Counter((d,*t) for d in (0,1) for t in inc[d]
                             if t[0]!='OBS-DP' or t[2]=='Gauge')
            self.value.append(2*score+int(bool(review-approved)))
            self.rows.append([v[0] for v in row])
            feat.append(cols)
            energy.append(z)
        self.value = np.array(self.value)
        self.jumps, self.code = np.unique(self.value, return_inverse=True)
        mat = np.zeros((len(feat),len(scale)))
        for i,cols in enumerate(feat):
            np.add.at(mat[i],cols,1)
        self.mat = mat*np.sqrt(scale)
        logit = np.asarray(energy)
        self.emission = np.exp(np.column_stack((logit,logit-np.outer(self.value%2,penalty))))
        self.emission /= self.emission.sum(0)
        self.hist = np.zeros((len(self.jumps),6))
        np.add.at(self.hist,self.code.ravel(),self.emission)


def unpack(x):
    return x//1616, (x//404)%4, (x//4)%101, (x//2)%2, x%2


lib = ctypes.CDLL(str(Path(__file__).with_name('balance.so')))
scatter = lib.scatter
scatter.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*6
scatter.restype = None


def advance(packet, prior):
    sites = []
    for i,field in enumerate(packet['sentences']):
        s = Lattice(field,packet['penalty'])
        if prior is None:
            prior = np.array([0]),np.array([[[1.],[0.],[0.]]])
            base = np.tile(packet['initial'],(3,1))
        elif i:
            base = packet['links'][i-1]
        else:
            base = np.add(packet['bridge'],packet['initial'])
        key,law = prior
        q,h,u,a,b = unpack(key)
        tilt = np.exp(np.outer(q/5,packet['pressure'])+np.outer(h/3,packet['escalation'])
                      +np.outer(a,packet['recheck'])+np.outer(u>=packet['quota'],packet['excess']))
        trans = np.exp(base)[None,:,:]*tilt[:,None,:]
        trans /= trans.sum(2,keepdims=True)
        routed = trans.transpose(0,2,1) @ law
        joint = np.zeros((24,2,3))
        np.add.at(joint,(4*q+h,a),routed.sum(2))
        s.prob = s.emission @ joint.sum(0).ravel()
        s.flow = np.zeros((24,42))
        s.flow[:,s.jumps] = joint.reshape(24,6) @ s.hist.T
        missing = s.mass-s.jumps[:,None]//2
        work = missing%10+2*(missing//10)+np.maximum(q+a-packet['service'][i],0)
        qn = np.minimum(work,5)
        un = u+work-qn
        hn = np.where(work>5,3,np.maximum(h-1,0))
        key,ix = np.unique(((4*qn+hn)*101+un)*4+2*b+s.jumps[:,None]%2,return_inverse=True)
        w = law.shape[2]
        result = np.zeros((len(key),3,w+s.mass))
        args = [np.ascontiguousarray(routed),s.hist,a.astype('i'),s.jumps.astype('i'),
                ix.astype('i'),result]
        scatter(len(q),w,w+s.mass,len(s.jumps),*(x.ctypes.data for x in args))
        prior = key,result
        q,h,u,a,b = unpack(key)
        s.div = np.bincount((101*q+u)*2+a,weights=result.sum((1,2)),minlength=1212)
        sites.append(s)
    return sites,prior


# Cache by evidence only. A repeated call may have a different submitted history.
@lru_cache(maxsize=5)
def process(history):
    prior = process(history[:-1])[1] if len(history)>1 else None
    return advance(json.loads(history[-1]),prior)


opt = lib.balance
opt.argtypes = [ctypes.c_int,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*10
opt.restype = None


def compress(doc):
    past = tuple(json.dumps(d,sort_keys=True) for d in doc['history'])
    current = {k:v for k,v in doc.items() if k not in ('history','ledger','callbacks')}
    sites,(key,state) = process(past+(json.dumps(current,sort_keys=True),))
    q,h,u,a,b = unpack(key)
    table = state.sum(1)
    cdf = np.zeros((7,table.shape[1]))
    cdf[0] = table.sum(0)
    np.add.at(cdf,1+(u>=doc['quota']),table)
    np.add.at(cdf,3+2*(h>0)+a,table)
    cdf = cdf.cumsum(1)
    n = len(sites)
    grams,linear = [],[]
    for s in sites:
        g = s.mat@s.mat.T
        grams.append(g.ravel())
        linear.append(g@s.prob)
    out = np.empty((K,n),np.int32)
    arrays = [
        np.array([x+y for x,y in zip(doc['ledger'],doc['callbacks'])],np.int32),np.array(doc['service'],np.int32),
        np.array([s.mass for s in sites],np.int32),
        np.array([len(s.rows) for s in sites],np.int32),
        np.concatenate([s.value for s in sites]).astype(np.int32),
        np.concatenate(grams),np.concatenate(linear),
        np.stack([np.r_[s.flow.ravel(),s.div.ravel()] for s in sites]),
        cdf,out]
    opt(n,cdf.shape[1],doc['quota'],*(v.ctypes.data for v in arrays))
    return [[s.rows[k] for s,k in zip(sites,row)] for row in out]
