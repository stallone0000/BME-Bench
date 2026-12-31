from pathlib import Path
p=Path('solution/features.py')
s=p.read_text().replace('y[:, :8]', 'y').replace('missing[:, :8]', 'missing').replace('clean[:, :8]', 'clean').replace('    missing = np.zeros(y.shape[:2], bool)\n','').replace('11**2','10**2')
s=s[:s.index('    # Estimate each')]+'''    jump = np.zeros_like(y)
    jump[rows, regions] = y[rows, regions] - predicted
    return clean.reshape(x.shape), jump


def _local(jump, saved):
    # A repeated displacement across one edge has a coherent RGB direction.
    # Isotropic tile errors can have equally large magnitudes. Cluster
    # antipodal residuals and score weak clusters against earlier visits.
    modes = np.zeros((10,30))
    for r in range(8):
        z = jump[:,r]
        z = z[(z*z).sum(1) > 12**2]
        if len(z) < 2:
            continue
        unit = z / np.linalg.norm(z,axis=1,keepdims=True)
        hist = saved[r]
        candidates = np.vstack([unit] + hist)
        dot = np.abs(candidates @ unit.T)
        votes = np.sum(dot > .993, axis=1).astype(float)
        votes[len(z):] += 1.7
        i = votes.argmax()
        if votes[i] < 3.5:
            continue
        cluster = z[dot[i] > .993]
        scatter = cluster.T @ cluster
        if i >= len(z):
            scatter += 15000*np.outer(candidates[i],candidates[i])
        axis = np.linalg.eigh(scatter)[1][:,-1]
        # Reduce the influence of marginal directions inside the cluster.
        for _ in range(2):
            distance = np.sum((z - np.outer(z @ axis,axis))**2,axis=1)
            prob = 1/(1+(distance/6.)**2)
            scatter = z.T @ (z*prob[:,None])
            if i >= len(z):
                scatter += 15000*np.outer(candidates[i],candidates[i])
            axis = np.linalg.eigh(scatter)[1][:,-1]
        hist.append(axis)
        modes[r,3*r:3*r+3] = axis
    return modes.T @ modes


'''+s[s.index('def observations'):]
s=s.replace('return x, np.zeros((30,30))','return x, np.zeros_like(y)').replace('x, local =','x, jump =').replace('spectra=[]','spectra=[], axes=[[] for _ in range(8)]').replace("return history, best['noise'], local","return history, best['noise'], _local(jump, best['axes'])").replace('return np.sqrt((diff**2).sum()/30)','return np.sqrt(np.mean(np.minimum((diff**2).sum(1),.20)))').replace('> .32','> .27')
p.write_text(s)
