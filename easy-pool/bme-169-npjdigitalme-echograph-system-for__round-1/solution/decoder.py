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
    def __init__(self, s):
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
            self.value.append(sum(weight(u)*count for u,count in (Counter(units)&gold).items()))
            self.rows.append([v[0] for v in row])
            feat.append(cols)
            energy.append(z)
        self.value = np.array(self.value)
        self.jumps, self.code = np.unique(self.value, return_inverse=True)
        mat = np.zeros((len(feat),len(scale)))
        for i,cols in enumerate(feat):
            np.add.at(mat[i],cols,1)
        self.mat = mat*np.sqrt(scale)
        self.emission = np.exp(energy)
        self.emission /= self.emission.sum(0)
        self.hist = np.zeros((len(self.jumps),3))
        np.add.at(self.hist,self.code,self.emission)

# Row index 4*q+h. Keep the two additive functionals in separate bands.
def advance(packet, prior):
    q,h = np.divmod(np.arange(24),4)
    tilt = np.exp(np.outer(q/5,packet['pressure'])+np.outer(h/3,packet['escalation']))
    sites = []
    for i,field in enumerate(packet['sentences']):
        s = Lattice(field)
        if prior is None:
            prior = np.zeros((24,3,2,1))
            prior[0,0,:,0] = 1
            base = np.tile(packet['initial'],(3,1))
        elif i:
            base = packet['links'][i-1]
        else:
            base = np.add(packet['bridge'],packet['initial'])
        trans = np.exp(base)[None,:,:]*tilt[:,None,:]
        trans /= trans.sum(2,keepdims=True)
        w = prior.shape[-1]
        routed = (trans.transpose(0,2,1) @ prior.reshape(24,3,-1)).reshape(prior.shape)
        joint = routed[:,:,0].sum(2)
        s.prob = s.emission @ joint.sum(0)
        s.flow = np.zeros((24,21))
        s.flow[:,s.jumps] = joint @ s.hist.T
        prior = np.zeros((24,3,2,w+s.mass))
        left = np.maximum(q-packet['service'][i],0)
        for m,prob in zip(s.jumps,s.hist):
            missing = s.mass-m
            workload = left+missing%10+2*(missing//10)
            idx = 4*np.minimum(workload,5)+np.where(workload>5,3,np.maximum(h-1,0))
            spill = np.maximum(workload-5,0)
            vals = routed*prob[None,:,None,None]
            for a in np.flatnonzero(joint.sum(1)):
                b,d = idx[a],spill[a]
                prior[b,:,0,m:m+w] += vals[a,:,0]
                prior[b,:,1,d:d+w] += vals[a,:,1]
        s.div = np.zeros((6,81))
        u = prior[:,:,1].sum(1).reshape(6,4,-1).sum(1)
        s.div[:,:u.shape[1]] = u[:,:81]
        sites.append(s)
    return sites,prior


@lru_cache(maxsize=8)
def prefix(history):
    if history:
        return advance(json.loads(history[-1]),prefix(history[:-1]))[1]


opt = ctypes.CDLL(str(Path(__file__).with_name('balance.so'))).balance
opt.argtypes = [ctypes.c_int,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*10
opt.restype = None


def compress(doc):
    past = tuple(json.dumps(d,sort_keys=True) for d in doc['history'])
    sites,state = advance(doc,prefix(past))
    cdf = state[:,:,0].sum((0,1)).cumsum()[:-1]
    split = state[:,:,0].sum(1).reshape(6,4,-1).sum(0)
    stratified = np.stack([split[0],split[1:].sum(0)]).cumsum(1)
    n = len(sites)
    grams,linear = [],[]
    for s in sites:
        g = s.mat@s.mat.T
        grams.append(g.ravel())
        linear.append(g@s.prob)
    out = np.empty((K,n),np.int32)
    arrays = [
        np.array(doc['ledger'],np.int32),np.array(doc['service'],np.int32),
        np.array([s.mass for s in sites],np.int32),
        np.array([len(s.rows) for s in sites],np.int32),
        np.concatenate([s.value for s in sites]).astype(np.int32),
        np.concatenate(grams),np.concatenate(linear),
        np.stack([np.r_[s.flow.ravel(),s.div.ravel()] for s in sites]),
        np.r_[cdf,stratified.ravel()],out]
    opt(n,len(cdf),0,*(v.ctypes.data for v in arrays))
    return [[s.rows[k] for s,k in zip(sites,row)] for row in out]
