from pathlib import Path
import shutil
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
root=a/'a-controls'
shutil.copytree(a/'round0/nop',root/'nop',dirs_exist_ok=True)
s=(t/'solution/inverse.py').read_text()
net=(t/'solution/connect.py').read_text()
for name in ['strong_competent_baseline','decoupled_or_static','standalone_bypass','spatial_l2']:
    p=root/name
    p.mkdir(exist_ok=True)
    shutil.copy2(t/'solution/solve.sh',p/'solve.sh')
    code=s
    if name=='strong_competent_baseline':
        # Approximate posterior in each pair; smooth source estimates using marginal uncertainties.
        code=code[:code.index('        # Start with')]+'''        damp = max(.0002,.07*.35**it)
        H += np.eye(dim)*(damp*np.diagonal(H,axis1=1,axis2=2))[:,None,:]
        D = np.linalg.inv(H)
        step = -(D@g[...,None])[...,0]
        x += step/np.maximum(1.,np.max(np.abs(step[:,:10]),1,keepdims=True)/1.35)
    # Posterior mean of the atlas given independent Gaussian approximations.
    var = np.diagonal(D,axis1=1,axis2=2)[:,:10].reshape(b,n,5)
    score = x[:,:10].reshape(b,n,5)
    load = d['basis']*np.sqrt(1-q*q)
    for j in range(5):
        v = np.clip(var[:,:,j],1e-6,.9999)
        noise = v/(1-v)
        loc = score[:,:,j]/(1-v)
        At = load.swapaxes(-1,-2)/(q*q+noise)[:,None,:]
        z = np.linalg.solve(np.eye(load.shape[-1])+At@load,At@loc[...,None])
        score[:,:,j] = ((load@z)[...,0]*noise+q*q*loc)/(noise+q*q)
    x[:,:10] = score.reshape(p,10)
'''+code[code.index('    return (base+scale'):]
        code=code[:code.index('    F = np.einsum')]+code[code.index('    x = np.zeros'):]
    if name=='spatial_l2':
        code=code.replace('        c = max(2.7,16.*.64**it)\n        w = good/(1+(e/c)**2)','        w = good/(.945+.055*100)')
    if name=='decoupled_or_static':
        code=code[:code.index('def _fit')]+'''def identify(batch):
    # Static prior, with genuine conditioning and complete connected dynamics.
    theta = np.broadcast_to(batch['mean'][:,None],(*batch['start'].shape[:2],4)).copy()
    _condition(batch,theta.reshape(-1,4).T,False)
    return theta
'''
    if name=='standalone_bypass':
        prefix=(t/'environment/column.py').read_text().split('def identify')[0]
        code='\n'+prefix.replace('def advance(','def private_step(')+code.replace('return advance(','return private_step(')
    (p/'inverse.py').write_text(code)
    (p/'connect.py').write_text(net)
