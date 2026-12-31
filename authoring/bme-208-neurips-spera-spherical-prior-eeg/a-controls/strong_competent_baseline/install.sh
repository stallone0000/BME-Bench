set -eu
python3 - <<'PY'
from pathlib import Path
p = Path('eeg/inference.py')
s = p.read_text()
i = s.index('        weights = softmax')
j = s.index('        self.last = np.zeros', i)
p.write_text(s[:i] + '''        # Estimate routing on the uninterrupted bank, whose clock is known.
        # Integrate over all contact labels using the predictive joint prior.
        stable = 10*(m//2)
        full_ll = (-.5*np.sum(z[:,0,:,:stable]**2, axis=-1)
                   - np.log(np.diagonal(root[:,0,:,:stable,:stable],axis1=-2,axis2=-1)).sum(-1))
        route = softmax(full_ll + np.log(prior.sum(1))).sum(1).argmax()
        # Decode both banks jointly conditional on that estimate.
        weights = np.zeros_like(prior)
        weights[route] = softmax(loglik[route] + np.log(prior[route]))
''' + s[j:])
PY
