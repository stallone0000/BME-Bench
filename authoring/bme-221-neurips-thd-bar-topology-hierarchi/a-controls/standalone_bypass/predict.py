"""Independent feed-forward denoiser and residual codebook adapter."""
import numpy as np
from model.standard_1020_chorder import ms_ch_dict, standard_1020


def predict(frame):
    # Suppress large contact spikes and retain only dimensions
    # distinguishable from the three interference monitors.
    bank, aux, y = frame['bank'], frame['aux'], frame['eeg']
    x = y@bank.T / 100
    for width in [15., 6., 4., 4.]:
        x += np.clip(y-x@bank, -width, width) @ bank.T/100
    a = aux @ bank.T/100
    proj = np.eye(6)-np.linalg.pinv(a)@a
    x -= np.einsum('i,ijk->jk',frame['switch'].mean(0),frame['field'])
    return dict(zip(frame['names'],x@proj))


def adapt(frame):
    obs = predict(frame)
    atoms = frame['book'] @ ((frame['kernels']+np.eye(6))*.5).transpose(0,2,1)
    fitted = np.zeros((90,6))
    probs = []
    a = frame['aux'] @ frame['bank'].T/100
    proj = np.eye(6)-np.linalg.pinv(a)@a
    parent = {}
    for level, groups in enumerate(ms_ch_dict.values()):
        for group in groups:
            node = len(probs)
            if level >= 2:
                prior = parent[group[0]] @ frame['local_p'][node-4]
            else:
                prior = np.full(5,.2)
            values = [obs[c]-fitted[standard_1020.index(c)]@proj for c in group if c in obs]
            if values:
                residual = np.mean(values,0)-atoms[level]@proj
                ll = -.5*(residual**2).sum(1)/(4.+(4-level)*5.)
                prior = prior * np.exp(ll-ll.max())
            p = prior/prior.sum()
            probs.append(p)
            for c in group:
                parent[c] = p
                fitted[standard_1020.index(c)] += p@atoms[level]
    return np.array(probs), np.linalg.norm(fitted.reshape(90,3,2),axis=-1)
