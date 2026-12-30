"""Independent summation of the law of each review outcome."""
from collections import Counter
import itertools
import numpy as np
from reader import materialize

K = 16


def facts(annotation):
    nodes = annotation['entities']
    result = []
    for key, node in nodes.items():
        if node['relations']:
            continue
        deps = sorted((kind, child['tokens'].lower(), child['label'])
                      for child in nodes.values() for kind, dst in child['relations']
                      if dst == key)
        weight = 10 if node['label']=='MEAS' or any(d[-1]=='MEAS' for d in deps) else 1
        result.append((node['tokens'].lower(), node['label'], tuple(deps), weight))
    return result


def ledger(s):
    gold = Counter(facts(materialize(s)))
    mass = sum(f[-1]*n for f,n in gold.items())
    table = {}
    allowed = [range(-int(opt),len(group)) for opt,group in zip(s['optional'],s['groups'])]
    for row in itertools.product(*allowed):
        present = [(i,s['groups'][i][a]) for i,a in enumerate(row) if a>=0]
        if len({(s['ports'][i],a[4]) for i,a in present}) != len(present):
            continue
        info = materialize(s,row)
        units = facts(info)
        assert sum(u[-1] for u in units)==mass
        credit = sum(u[-1]*v for u,v in (Counter(units)&gold).items())
        entities = [tuple(a[:3]) for i,a in present]
        edges = [(*a[:2],*s['roots'][a[4]][:2],a[3]) for i,a in present]
        logs = [sum(a[5][m]+a[6][m] for i,a in present) for m in range(3)]
        table[row] = (entities,edges,units,credit,logs)
    return table,mass


def evaluate(doc, result):
    rows, marks = result
    n = len(doc['sentences'])
    if (len(rows)!=K or any(len(row)!=n for row in rows) or len(marks)!=K or
        any(len(x)!=n for x in marks)):
        raise ValueError('ensemble dimensions')
    local, evidence, costs, observed = [], [], [], []
    total = 0
    for i,s in enumerate(doc['sentences']):
        table,mass = ledger(s)
        total += mass
        picked = []
        for j in range(K):
            x = rows[j][i]
            if (type(x)!=list or any(type(a)!=int for a in x) or tuple(x) not in table):
                raise ValueError('illegal extraction')
            event = table[tuple(x)]
            count = marks[j][i]
            if (type(count)!=list or any(type(a)!=int for a in count) or
                count!=[event[3],mass,mass]):
                raise ValueError('audit counts')
            picked.append(event)
        records = list(table.values())
        weight = np.exp([r[4] for r in records])
        norm = weight.sum(0)
        evidence.append(norm)
        prob = weight/norm
        conditional = np.zeros((21,3))
        np.add.at(conditional,[r[3] for r in records],prob)
        costs.append(conditional)
        observed.append(np.array([r[3] for r in picked]))
        local.append((records,prob,picked,mass,len(s['groups'])))
    # mode and cumulative matched mass
    transition = np.exp(doc['links'])
    left = []
    dist = np.exp(doc['initial'])[None,:]
    for i in range(n):
        prev = (dist @ transition[i-1] if i else dist)*evidence[i]
        prev /= prev.sum()
        left.append(prev.sum(0))
        dist = np.zeros((len(prev)+20,3))
        for amount in np.flatnonzero(costs[i].sum(1)):
            dist[amount:amount+len(prev)] += prev*costs[i][amount]
    obs = np.array(observed)
    cdf = dist.sum(1).cumsum()[:total]
    approx = np.bincount(obs.sum(0),minlength=total).cumsum()[:total]/K
    error = np.zeros(5)
    error[4] = abs(cdf-approx).sum()/total
    error[4] /= (0.00050 + abs(cdf-np.rint(K*cdf)/K).sum()/total)
    right = np.ones(3)
    for i in reversed(range(n)):
        posterior = left[i]*right
        records,prob,picked,mass,g = local[i]
        weights = prob @ (posterior/posterior.sum())
        for a in range(3):
            diff = Counter()
            for rec,w in zip(records,weights):
                for key in rec[a]:
                    diff[key] += w
            for rec in picked:
                for key in rec[a]:
                    diff[key] -= 1/K
            error[a] += sum(d*d*(key[-1] if a==2 else 1)
                            for key,d in diff.items())/((mass if a==2 else g)*n)
        if i:
            joint = left[i-1][:,None]*transition[i-1]*(right*evidence[i])
            pair = costs[i-1] @ (joint/joint.sum()) @ costs[i].T
            np.add.at(pair,(obs[i-1],obs[i]),-1/K)
            error[3] += (pair**2).sum()/(n-1)
            right = transition[i-1] @ (right*evidence[i])
            right /= right.sum()
    return error
