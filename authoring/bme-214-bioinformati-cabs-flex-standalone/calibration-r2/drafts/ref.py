def ref_fractions(weights, bias, contacts):
    from scipy.spatial.distance import pdist, squareform
    n = int((7 + np.sqrt(1 + 8*contacts.shape[1])) / 2)
    kernel = np.exp(-squareform(pdist(contacts, 'cityblock')) / (.65*n))
    p = weights / weights.sum()
    m = np.vstack((p, np.zeros_like(p)))
    collection, logs = [], []
    for alpha, tau in ((.35,.45), (.48,.90)):
        transition = tau * kernel * p[None,:]
        transition += np.diag(1-transition.sum(axis=1))
        for b, probe in zip(bias, np.roll(bias,-1,axis=0)):
            rate = (.8 / (1 + 1/probe)) * np.exp(-contacts.sum(1)/n)
            tagged = -np.expm1(-rate)*m[0]
            m += np.stack((-tagged,tagged))
            aff = np.array([b, np.sqrt(b)*3])
            def residual(z):
                return (m * (1/(1+np.exp(-z)/aff))).sum() - alpha
            z = brentq(residual, -40, 40, xtol=1.e-14)
            logs.append(z)
            collection.append(m/(1+np.exp(-z)/aff))
            free = m/(1+np.exp(z)*aff)
            m = (free/free.sum()) @ transition
    rows = np.array(collection+[m])
    y = rows.sum(axis=2)
    conditional = rows.reshape(-1,len(p))/y.reshape(-1,1)
    return conditional, np.array(logs), y[:,1]/y.sum(axis=1)


