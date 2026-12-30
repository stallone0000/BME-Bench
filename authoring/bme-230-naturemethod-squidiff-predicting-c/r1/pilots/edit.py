from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
p=t/'tests/grader.py'
s=(a.parents[1]/'easy-pool'/(a.name+'__round-0')/'tests/grader.py').read_text()
s=s[:s.index('def compute_losses')] + '''def conservation(cell,batch):
    meter=batch['meter']
    draws=cell.astype(float)[...,1].sum((2,3)).cumsum(1)
    err=float(abs(draws[meter>=0]-meter[meter>=0]).max())
    return [] if err <= 1e-5 else [f"meter error {err:.8g}"]


def compute_losses(atlas,cell,cap,target,modes):
    # Integrate the squared and log scores over the conditional outcome law.
    def quadratic(pred,truth):
        return ((pred-truth)**2 + truth*(1-truth)).mean()

    def risks(p,h):
        q=p.sum(-1)
        ref=target.sum(-1)
        expr=np.einsum("ntcp,ncpg->ntcg",q,atlas)
        center=np.einsum("ntcp,ncpg->ntcg",ref,atlas)
        second=np.einsum("ntcp,ncpg->ntcg",ref,atlas**2)
        return dict(expression=float(np.mean((expr-center)**2+second-center**2)),
                    phase=float(10*quadratic(q.cumsum(-1)[...,:10],ref.cumsum(-1)[...,:10])),
                    activity=float(quadratic(p[...,1].sum(-1),target[...,1].sum(-1))),
                    capture=float(3*quadratic(h,modes)),
                    state=float(-(target*np.log(np.maximum(1.e-12,p))).sum((-1,-2)).mean()))
    return risks(cell.astype(float),cap.astype(float)),risks(target,modes)


''' + s[s.index('def write_results'):]
s=s.replace('batch, atlas_ref, true_s, true_m = generate_regime','batch, atlas_ref = generate_regime').replace('regime_data.append((sp, batch, atlas_ref, true_s, true_m))','regime_data.append((sp, batch, atlas_ref))').replace('for sp, b, _, _, _','for sp, b, _').replace('for sp, batch, atlas_ref, true_s, true_m','for sp, batch, atlas_ref')
s=s.replace('            if name == "edge_determinism":','            if not errs:\n                errs.extend(conservation(rec["cell"], batch))\n            if name == "edge_determinism":')
s=s.replace('    regime_losses = []','    from posterior import distribution\n    regime_losses = []\n    floors = []')
s=s.replace('        losses = None','        losses = floor = None')
s=s.replace('            losses = compute_losses(atlas_ref, rec["cell"], rec["capture"], true_s, true_m)','''            errs.extend(conservation(rec["cell"], batch))
            target,modes=distribution(batch,atlas_ref)
            assert not conservation(target,batch)
            losses,floor = compute_losses(atlas_ref,rec["cell"],rec["capture"],target,modes)
            floors.append(floor)''')
s=s.replace('                val = losses[metric]','                val = losses[metric]/floor[metric]').replace('            "losses": losses,','            "losses": losses, "conditional_minima": floor,\n            "ratios": {k: losses[k]/floor[k] for k in losses} if losses else None,')
s=s.replace('float(np.mean([r[m] for r in regime_losses]))','float(np.mean([r[m] for r in regime_losses])/np.mean([r[m] for r in floors]))').replace('float(np.max([r[m] for r in regime_losses]))','float(np.max([r[m]/f[m] for r,f in zip(regime_losses,floors)]))')
s=s.replace('all 12','all six').replace('across all six regimes','across all six regimes').replace('Pooled unweighted mean SLA','Ratio of pooled unweighted means').replace('max_regime_losses','max_regime_ratios').replace('pooled_losses','pooled_ratios')
s=s.replace('1.0 + 1e-9','1.0')
p.write_text(s)
