"""Discrete posterior approximation with simultaneous local and document balancing."""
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
                span = column(('n',*a[:3]), .9/g)
                arc = column(('r',*a[:2],a[3],dst), 1/g)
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
                cols.append(column(('u',u), .38*weight(u)/self.mass))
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
        self.norm = self.emission.sum(0)
        self.hist = np.zeros((len(self.jumps),3))
        np.add.at(self.hist,self.code,self.emission)

    def prepare(self, mode):
        self.p = self.emission @ mode
        self.p /= self.p.sum()
        self.mean = self.p @ self.mat
        self.gram = self.mat @ self.mat.T
        self.cross = self.mat @ self.mean
        self.bias = self.gram.diagonal()-2*K*self.cross


def posterior(doc):
    sites = [Lattice(s) for s in doc['sentences']]
    trans = np.exp(doc['links'])
    alpha = np.exp(doc['initial'])[None,:]
    for i,site in enumerate(sites):
        if i:
            alpha = alpha @ trans[i-1]
        site.left = alpha.sum(0)
        nxt = np.zeros((len(alpha)+site.mass,3))
        for d,prob in zip(site.jumps,site.hist):
            nxt[d:d+len(alpha)] += alpha*prob
        alpha = nxt/nxt.sum()
    beta = np.ones(3)
    for i in reversed(range(len(sites))):
        s = sites[i]
        s.prepare(s.left*beta)
        if i:
            prev = sites[i-1]
            joint = (prev.left[:,None]*trans[i-1])*beta
            pair = prev.hist @ joint @ s.hist.T
            prev.pair = K*pair/pair.sum()
            beta = trans[i-1] @ (s.norm*beta)
            beta /= beta.sum()
    pmf = alpha.sum(1)
    return sites, pmf


def local_design(s):
    # Build a discrete measure one replica at a time, then exchange its atoms.
    linear = np.zeros(len(s.p))
    chosen = []
    for j in range(1,K+1):
        v = np.argmin(s.gram.diagonal()+2*(linear-j*s.cross))
        chosen.append(v)
        linear += s.gram[v]
    x = np.array(chosen)
    for _ in range(9):
        moved = False
        for j,old in enumerate(x):
            linear -= s.gram[old]
            costs = 2*linear+s.bias
            v = np.argmin(costs)
            if costs[v]+1e-10 < costs[old]:
                moved = True
                x[j] = v
            linear += s.gram[x[j]]
        if not moved:
            break
    return x


def align(sites, rows, target):
    # Sort partial sums against unfilled quantile budgets.
    sums = np.zeros(K,dtype=int)
    for s,r in zip(sites,rows):
        order = np.argsort(target-sums,kind='stable')
        r[order] = r[np.argsort(s.value[r],kind='stable')]
        sums += s.value[r]
    return sums


def refine(sites, rows, target, sums):
    n = len(rows)
    labels = np.stack([s.code[r] for s,r in zip(sites,rows)])
    mismatch = []
    for i,s in enumerate(sites[:-1]):
        m = -s.pair
        np.add.at(m,(labels[i],labels[i+1]),1.)
        mismatch.append(m)
    rng = np.random.default_rng(891)
    for sweep in range(8):
        penalty = [.08,.15,.27,.5,.85,1.3][min(sweep,5)]
        for i in rng.permutation(n):
            s = sites[i]
            r = rows[i]
            # Neighbour tables are in local-code by neighbour-code order.
            neighbors = []
            if i:
                neighbors.append((mismatch[i-1].T,labels[i-1]))
            if i+1<n:
                neighbors.append((mismatch[i],labels[i+1]))
            # Exchange graph assignments between replicas. This leaves all
            # within-sentence statistics unchanged.
            code = labels[i]
            for _ in range(9):
                delta = s.jumps[code][None,:]-s.jumps[code][:,None]
                err = (sums-target)[:,None]
                cost = penalty*(abs(err+delta)-abs(err))
                for mat,other in neighbors:
                    cross = mat[code[None,:],other[:,None]]
                    cost += .52*(cross-cross.diagonal()[:,None]+(other[:,None]!=other[None,:]))
                cost = cost+cost.T
                a,b = divmod(cost.argmin(),K)
                if cost[a,b] > -1e-9:
                    break
                for mat,other in neighbors:
                    for j,k in ((a,b),(b,a)):
                        mat[code[j],other[j]] -= 1
                        mat[code[k],other[j]] += 1
                sums[a] += delta[a,b]
                sums[b] -= delta[a,b]
                r[a],r[b] = r[b],r[a]
                code[a],code[b] = code[b],code[a]
            # Conditional re-optimization against the remaining replicas.
            linear = s.gram[r].sum(0)
            for j in rng.permutation(K):
                old = r[j]
                linear -= s.gram[old]
                residual = sums[j]-target[j]-s.value[old]
                step = penalty*abs(residual+s.jumps)
                for mat,other in neighbors:
                    mat[code[j],other[j]] -= 1
                    step += .52*mat[:,other[j]]
                cost = 2*linear+s.bias+step[s.code]
                v = cost.argmin()
                if cost[v]+1e-9 < cost[old]:
                    r[j] = v
                    code[j] = s.code[v]
                    sums[j] += s.value[v]-s.value[old]
                for mat,other in neighbors:
                    mat[code[j],other[j]] += 1
                linear += s.gram[r[j]]


def compress(doc):
    sites, pmf = posterior(doc)
    target = np.searchsorted(pmf.cumsum(), (np.arange(K)+.5)/K)
    rows = [local_design(s) for s in sites]
    sums = align(sites,rows,target)
    refine(sites,rows,target,sums)
    polish(sites,rows,pmf)
    return [[s.rows[r[j]] for s,r in zip(sites,rows)] for j in range(K)]


def polish(sites, rows, pmf):
    # For one replica, keep sufficient statistics of the others fixed. Local
    # changes act on a chain, with a terminal charge on the entire report.
    codes = np.stack([s.code[r] for s,r in zip(sites,rows)])
    linear = [s.gram[r].sum(0) for s,r in zip(sites,rows)]
    pair = [-s.pair for s in sites[:-1]]
    for i,m in enumerate(pair):
        np.add.at(m,(codes[i],codes[i+1]),1.)
    for s in sites:
        s.by_value = [np.flatnonzero(s.code==k) for k in range(len(s.jumps))]
    rng = np.random.default_rng(1923)
    totals = np.sum([s.value[r] for s,r in zip(sites,rows)],axis=0)
    expected = K*pmf.cumsum()
    for sweep in range(5):
        for j in rng.permutation(K):
            path = []
            best = None
            for i,(s,r) in enumerate(zip(sites,rows)):
                linear[i] -= s.gram[r[j]]
                cost = 2*linear[i]+s.bias
                choices = np.array([idx[cost[idx].argmin()] for idx in s.by_value])
                if i:
                    edge = pair[i-1]
                    edge[codes[i-1,j],codes[i,j]] -= 1.
                    val = best[:,None,:]+.60*edge[:,:,None]
                    pred = val.argmin(axis=0)
                    prev = val.min(axis=0)
                else:
                    pred = None
                    prev = np.zeros((len(choices),1))
                path.append((pred,choices))
                width = prev.shape[1]
                best = np.full((len(choices),width+s.jumps[-1]),np.inf)
                for k,d in enumerate(s.jumps):
                    best[k,d:d+width] = prev[k]+cost[choices[k]]
            # Integrated absolute error change for every possible new score.
            bins = np.bincount(totals,minlength=len(pmf))
            bins[totals[j]] -= 1
            gap = bins.cumsum()-expected
            price = np.cumsum((abs(gap+1)-abs(gap))[::-1])[::-1]
            final = best + [.55,1.15,2.0,3.0,4.0][sweep]*price[:best.shape[1]]
            k,d = divmod(final.argmin(),best.shape[1])
            totals[j] = d
            for i in reversed(range(len(sites))):
                s = sites[i]
                pred,choices = path[i]
                codes[i,j] = k
                v = choices[k]
                rows[i][j] = v
                linear[i] += s.gram[v]
                d -= s.jumps[k]
                if i:
                    k = pred[k,d]
                    pair[i-1][k,codes[i,j]] += 1.
