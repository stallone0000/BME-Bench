"""A standalone regularized survival predictor on raw descriptors."""
import numpy as np
from scipy.optimize import minimize


def predict(x, labels):
    hist = len(labels)
    raw = x.reshape(len(x), -1)
    centered = raw - np.nanmedian(raw[:hist], axis=0)
    features = np.column_stack((np.nan_to_num(centered).clip(-3,3), np.isnan(raw)))
    design = features[:hist]
    event, time = labels.T
    t = time.astype(int)
    counts = np.bincount(t, event)

    def mass(beta):
        weight = np.exp(design @ beta)
        risk = np.bincount(t,weight)[::-1].cumsum()[::-1]
        return weight, risk

    def value_grad(beta):
        w, risk = mass(beta)
        logloss = counts @ np.log(risk) - event @ (design @ beta)
        residual = w * np.cumsum(counts/risk)[t] - event
        return logloss + 15*(beta @ beta), design.T @ residual + 30*beta

    result = minimize(value_grad, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    assert result.success
    beta = result.x
    H = np.cumsum(counts/mass(beta)[1])[[12,36,60]]
    return np.exp(-H * np.exp(features[hist:] @ beta)[:,None])


if __name__ == "__main__":
    rng = np.random.default_rng(117)
    x = rng.normal(size=(2560,3,16))
    x[rng.random(x.shape)<.15] = np.nan
    labels = np.column_stack((rng.integers(2,size=1024),rng.integers(1,73,size=1024)))
    survival = predict(x,labels)
    assert survival.shape == (1536,3) and np.all(np.diff(survival,axis=1)<=0)
    print('Standalone fitted survival curves', survival.shape)
