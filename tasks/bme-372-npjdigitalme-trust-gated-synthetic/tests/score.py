import numpy as np
from gate import eligible
from runner import features


def auc(y, scores):
    d = scores[y==1,None]-scores[None,y==0]
    return (np.sum(d>0)+.5*np.sum(d==0))/d.size


def evaluate(inputs, truth, source, p):
    train, labels = inputs[3:]
    target, y, nominal, val, test = truth
    delta = source-target
    energy = lambda x: np.mean(x*x,axis=(0,1,3,4))
    mu,beta = np.sqrt(energy(delta)/energy(target))
    ft, fs = features(train), features(source)
    error = fs-features(target)
    geometry = np.sqrt(np.mean(error**2))
    tail = np.mean(np.sort(np.sqrt(np.mean(error**2,axis=1)))[-10:])
    brier = np.mean((p-y)**2)
    choices = eligible(p,nominal)
    if not choices:
        raise ValueError("no balanced shortlist")
    ix = choices[-1]
    exposure = np.sqrt(np.mean(delta[ix]**2)/np.mean(target[ix]**2))
    fv, fx = features(val[0]), features(test[0])
    def decode(ix):
        f = np.vstack([ft,fs[ix]])
        lab = np.r_[labels,nominal[ix]]
        means = np.stack([f[lab==j].mean(0) for j in range(2)])
        z = f-means[lab]
        return np.linalg.solve(z.T@z/len(z)+.12*np.eye(6),means[1]-means[0])
    weights = [decode(i) for i in [[]]+choices]
    utility = [auc(val[1],fv@w) for w in weights]
    best = np.argmax(utility)
    if utility[best] <= utility[0]+.01:
        best = 0
    gain = auc(test[1],fx@weights[best])-auc(test[1],fx@weights[0])
    return np.array([mu,beta,geometry,brier,exposure,tail,gain,best>0,gain<-.01])
