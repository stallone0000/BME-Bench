from pathlib import Path
import shutil
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
s=t/'solution'
c=a/'a-controls'
inv=(s/'inverse.py').read_text()
net=(s/'connect.py').read_text()
def install(name,est,replay=net):
    root=c/name
    root.mkdir(exist_ok=True)
    shutil.copy2(s/'solve.sh',root/'solve.sh')
    (root/'inverse.py').write_text(est)
    (root/'connect.py').write_text(replay)

# Matched preparation, one-shot registration from invariant bundle sums,
# all five fields, full joint atlas and nuisance optimization and exact replay.
single=(a/'prelim2'/'inverse.py').read_text()
install('one_shot',single.replace('range(12):','range(1):'))
install('strong_competent_baseline',single.replace('range(12):','range(24):'))
# Full registration, local inverse only, then regional ridge smoothing.
local=inv[:inv.index('    for it in range(24):')]+'''    for it in range(18):
'''+inv[inv.index('        e = compute(x)'):inv.index('        # Start with a relaxed')]+'''        H += np.eye(dim)*(max(.001,.06*.35**it)*np.diagonal(H,axis1=1,axis2=2))[:,None,:]
        step = -np.linalg.solve(H,g[...,None])[...,0]
        x += step/np.maximum(1.,np.max(np.abs(step[:,:10]),1,keepdims=True)/1.25)
    local = x[:,:10].reshape(b,n,5)
    order,F,coef = _register(atlas,local)
    # Shrinkage of each estimate toward the fitted regional trend.
    noise = np.array([.18,.15,.23,.16,.075])
    x[:,:10] = (F@coef + (local-F@coef)*q**2/(noise**2+q**2)).reshape(p,10)
'''+inv[inv.index('    z = x[:,:10].reshape(b,-1,4,5)'):]
install('registered_two_stage',local.replace('25.*.58**(it%11) if it<16 else 0.', '25.*.58**it'))
# Fit the complete inverse model in detector coordinates, assuming wired order.
static=inv[:inv.index('    # Alternate exact')]+'''    return np.tile(np.arange(4),(atlas.shape[0],atlas.shape[1]//4,1)),atlas,None

'''+inv[inv.index('def _fit(d):'):]
install('decoupled_or_static',static)
# Independent, uninstrumented local operator, including during replay.
local_operator=(t/"environment/column.py").read_text().split("def identify")[0].split("def advance")[1]
install("standalone_bypass","\ndef _local"+local_operator+inv.replace("return advance(state","return _local(state"))
shutil.copytree(a/'round1/nop',c/'nop',dirs_exist_ok=True)
# Preserve the entire former estimator and give it the current replay.
bridge=c/'r1_reconnected'
bridge.mkdir(exist_ok=True)
shutil.copy2(c/'r1_winner/solve.sh',bridge/'solve.sh')
def rename(s):
    return s.replace('_condition','_conditioning2').replace('_tick','_tick2')
(bridge/'column.py').write_text((c/'r1_winner/column.py').read_text()+'\n'+rename(inv[:inv.index('from itertools')]))
(bridge/'network.py').write_text((t/'environment/network.py').read_text().split('def replay')[0]+rename(net))
