import sys, time
sys.path.insert(0, "/tests"); sys.path.insert(0, "/workspace")
import numpy as np, torch
import gen, truth
from src.review import restore

g = gen.build()
cnt = 0
for ri, name, li, H, st, regions, les in g:
    if li != 0:
        continue
    net = truth.Net(st)
    x = les["image"].reshape(256, -1); c = les["chart"]
    panel = restore({k: v.copy() for k, v in st.items()})
    tp = panel.predict(torch.from_numpy(les["image"]), torch.from_numpy(c)).numpy()
    npp = net.predict(x, c)
    w = truth.solve_weights(les["val_preds"], les["labels"])
    t0 = time.time()
    A = net.ig(x, c, w, regions)
    t1 = time.time()
    F1 = net.evidence(x, c, w); F0 = net.evidence(0 * x, 0 * c, w)
    # Riemann check on 4 pairs with torch
    sel = [0, 1, 2, 3]
    om = net.omega(w)
    e = torch.tensor(truth.E_VEC)
    S = 20000
    errs = []
    for i in sel:
        ts = (torch.arange(S, dtype=torch.float64) + 0.5) / S
        xi = torch.from_numpy(les["image"][i:i+1]).repeat(S, 1, 1, 1) * ts[:, None, None, None]
        ci = torch.from_numpy(c[i:i+1]).repeat(S, 1) * ts[:, None]
        xi.requires_grad_(True); ci.requires_grad_(True)
        L = panel(xi, ci)
        F = (torch.from_numpy(om)[:, None] * (L @ e)).sum()
        gx, gc = torch.autograd.grad(F, (xi, ci))
        gx = (gx.mean(0) * torch.from_numpy(les["image"][i])).numpy().reshape(3, H, H)
        gc = (gc.mean(0) * torch.from_numpy(c[i])).numpy()
        r = np.array([gx[:, regions == k].sum() for k in range(6)] + [gc[grp].sum() for grp in truth.CHART_GROUPS])
        errs.append(np.abs(r - A[i]).max())
    print(name, H, "pred", np.abs(tp - npp).max(), "kkt", truth.kkt_gap(w, les["val_preds"], les["labels"]), "w", np.round(w, 4),
          "rowsum", np.abs(A.sum(1) - (F1 - F0)).max(), "riemann", max(errs), "ig_t", round(t1 - t0, 2),
          "attr std", np.round(A.std(0), 3))
