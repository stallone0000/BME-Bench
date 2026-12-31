from pathlib import Path
src=Path(__file__).parent/'a-controls'
s=Path('solution/codec').read_text()
# Retain the same fault estimator, true nonlinear loss, view budget and
# amplitude refinement. Protect a fixed core and adapt the detail support.
strong=s[:s.index('        # Compute one')] + '''        tail = coeff.scatter(1,where,0.).norm(dim=1).clamp_min(.01)
        penalty = .115
        energy = coeff.abs()
        energy[:,:95] = torch.inf
        where = energy.topk(K).indices
        base = coeff.gather(1,where)
''' + s[s.index('        synthesis ='):]
(src/'strong').write_text(strong)
# Full support search, dedicate feature objective to first client only
s=s.replace('point @ mat.T).flatten(1)','point @ mat.T)[:,0].flatten(1)').replace('torch.eye(128,','torch.eye(64,').replace('math.sqrt(128)','math.sqrt(64)').replace('err.square().mean((1,2,3))','err[:,0].square().mean((1,2))')
(src/'decoupled').write_text(s)
