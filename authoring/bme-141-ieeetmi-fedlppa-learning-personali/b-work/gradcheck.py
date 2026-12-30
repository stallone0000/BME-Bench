import numpy as np, torch
import bphantom, bscore, bref
from context import features, broadcast, ConvBlock
import importlib.util, sys
spec = importlib.util.spec_from_file_location('dec', '/env/decoder.py')
dec = importlib.util.module_from_spec(spec); spec.loader.exec_module(dec)

sites = bphantom.make_federation(5, bphantom.REGIMES[0][1], features, broadcast)
case, T = sites[0]
rng = np.random.default_rng(0)
G = rng.uniform(0, 1, (2, 2, 13))
# torch reference using the supplied personalize
loc = torch.tensor(case['local']); rem = torch.tensor(case['remote'])
Gt = torch.tensor(G, requires_grad=True)
coef = dec.personalize(loc, rem, Gt)
x = torch.tensor(case['x']); base = torch.tensor(case['base'])
V = base[None] + torch.einsum('hjk,nak->hnaj', coef, x)
prep = bscore.prepare(case)
rr = torch.tensor(prep['rr']); Y = torch.tensor(prep['Y']); w = torch.tensor(prep['w'])
Z = (V[..., None] - rr) / 1.25
F = 0.5 * torch.sum(w[None] * (torch.nn.functional.softplus(Z) - Y[None] * Z)) + 0.012 * torch.sum((Gt - 0.6) ** 2) + 0.02 * torch.mean((V[0] - V[1]) ** 2)
F.backward()
f, g = bscore.objective(case, G, prep)
print('F', f, F.item(), 'grad maxdiff', np.max(np.abs(g - Gt.grad.numpy())), 'gmax', np.abs(g).max())
Vn = bscore.radii(case, G)
print('V diff', np.max(np.abs(Vn - V.detach().numpy())))
# Hessian check
H = bref._hess(case, G, prep)
e = 1e-6
Hn = np.zeros((52, 52))
for i in range(52):
    d = np.zeros(52); d[i] = e
    Hn[:, i] = (bscore.objective(case, G + d.reshape(2, 2, 13), prep)[1] - bscore.objective(case, G - d.reshape(2, 2, 13), prep)[1]).reshape(-1) / (2 * e)
print('H rel err', np.abs(H - Hn).max() / np.abs(Hn).max())
W = bref.calibrate(case)
print('kkt', bscore.kkt(case, W), 'W', np.round(W, 2))
# smoke case
image = np.ones((1, 16, 32, 3)) * .4
bank = np.ones((2, 4, 4)); heads = np.zeros((2, 2, 13))
sc = dict(image=image, mixing=np.eye(3), sigma=np.ones(2), base=np.full((1, 16, 2), [20., 10.]),
          labels=np.full((1, 16, 2, 32), -1, dtype=np.int8), x=features(image, bank[0], bank[1], 0),
          local=heads, remote=broadcast(bank[0], bank, heads, [1, 1], 0))
sc['labels'][0, 0, :, 4] = 1; sc['labels'][0, 0, :, 25] = 0
print('smoke kkt for ones', bscore.kkt(sc, np.ones((2, 2, 13))), 'for 0.6', bscore.kkt(sc, np.full((2, 2, 13), 0.6)))
