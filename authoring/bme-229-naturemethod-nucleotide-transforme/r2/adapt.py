from pathlib import Path
import re
t=Path('../../../tasks')/Path.cwd().parent.name
orig=Path('../../../easy-pool')/(t.name+'__round-1')
def get(name):return (orig/name).read_text()
def put(name,s):(t/name).write_text(s)
s=get('environment/model.py')+'''    trace: torch.Tensor
    bias: torch.Tensor
    pinned: torch.Tensor
    busy: torch.Tensor
'''
for sub in ['environment','tests/pristine']:put(sub+'/model.py',s)
s=get('tests/compiler_child.py')
for name,dt in [('trace','float64'),('bias','float64'),('pinned','bool'),('busy','bool')]:
    s=s.replace('                        error=torch.tensor',f'                        {name}=torch.tensor(hist_dict["{name}"], dtype=torch.{dt}),\n                        error=torch.tensor')
    s=s.replace('                        "error": history.error',f'                        "{name}": history.{name}.clone(),\n                        "error": history.error')
put('tests/compiler_child.py',s)
s=get('tests/replay_worker.py')
s=s.replace('        "error": history.error','''        **{key: getattr(history, key).numpy().copy() for key in ("trace","bias","pinned","busy")},
        "error": history.error''')
s=s.replace('        if history is None:', '''        # The interval evidence stored with each K/V row is path dependent.
        trace = (attn1.mean(1)[:, ids] @ ind[ids])
        if history is None:''',1)
s=s.replace('B[v, j] = history.rows[v, r]', '''B[v, j] = history.rows[v, r]
                        trace[v, j] = history.trace[v, r]''')
s=s.replace('        finite = bool(','''        target = dense["attention_map_2"] @ ((ind + M_den[0].mean(1))[:,None] * 0.5)
        rollout = attn2 @ ((ind_sub + trace)[:,None] * 0.5)
        finite = bool(''')
s=s.replace('A = M_dep - M_den','A = torch.cat((M_dep - M_den, (rollout - target).unsqueeze(0)))').replace('float(A.mean(dim=(1, 3))','float(A[[0, 2]].mean(dim=(1, 3))')
s=s.replace('            "B": B,','            "B": B,\n            "trace": trace,')
s=s.replace('                    if addr_errs:', '''                    busy = torch.zeros(5, dtype=torch.bool)
                    pinned = torch.zeros(len(ids_t), dtype=torch.bool)
                    if history is not None:
                        prev = {p:j for j,p in enumerate(history.ids.tolist())}
                        for j, pos in enumerate(ids_t.tolist()):
                            bank = pos % 5
                            if pos not in prev:
                                if busy[bank]:
                                    addr_errs.append(f"Multiple admissions to bank {bank}")
                                busy[bank] = True
                                pinned[j] = True
                            else:
                                old = prev[pos]
                                pinned[j] = history.pinned[old]
                                if pinned[j] or history.busy[bank]:
                                    if not torch.equal(bias_t[1,:,j], history.bias[1,:,old]):
                                        addr_errs.append(f"Locked block 2 coefficients changed at {pos}")
                    if addr_errs:''')
s=s.replace('                        error=rep["E"]','''                        trace=rep["trace"].clone(), bias=bias_t.clone(),
                        pinned=pinned, busy=busy,
                        error=rep["E"]''')
s=s.replace('        "regimes": {},','        "diagnostics": [],\n        "regimes": {},')
s=s.replace('                    metrics = rep["metrics"]','''                    report["diagnostics"].append(dict(regime=rname,scan=spec.scan_idx,epoch=ep,
                        admissions=adm,pinned=int(pinned.sum()),busy=int(busy.sum()),
                        address_errors=addr_errs,conservation=cons))
                    metrics = rep["metrics"]''')
put('tests/replay_worker.py',s)
s=get('tests/verify_driver.py').replace('            "pooled": pooled,','            "diagnostics": worker_report.get("diagnostics", []),\n            "pooled": pooled,')
put('tests/verify_driver.py',s)
s=get('tests/hidden_regimes.py').replace('import random','import random\n\nOFFSET = 0')
s=s.replace('    seed = 7','    seed = OFFSET + 17')
put('tests/hidden_regimes.py',s)
