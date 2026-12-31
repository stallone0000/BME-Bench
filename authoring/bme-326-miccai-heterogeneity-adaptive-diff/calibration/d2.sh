#!/bin/bash
set -eu
cd /workspace
python3 - <<'PY'
from pathlib import Path
from textwrap import indent

def install(file, code):
    path = Path(file)
    path.write_text(path.read_text().replace('        raise NotImplementedError', indent(code.strip(), '        ')))

install('diffusion.py', '''
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
result = []
h,w = x1.shape[-2:]
y,x = np.indices((h,w),dtype=np.float32)
y,x = (2*y+1)/h-1,(2*x+1)/w-1
basis = np.stack([np.ones_like(x), x,y,x*y,x*x,y*y],-1)
for v,m,ref,sd in zip(x1[:,0].numpy(),body[:,0].numpy(),table.numpy(),sigma.numpy()):
    # Estimate smooth log receive sensitivity from the subcutaneous layer.
    dist = distance_transform_edt(m)
    mass = gaussian_filter(m.astype('f'),.72,mode='constant')
    obs = np.sqrt(np.maximum(v*v-sd*sd,0))
    shell = (dist>0)&(dist<=2.1)
    F = basis[shell]
    z = np.log(np.maximum(.1,obs[shell]/mass[shell])/ref[0,0])
    prior = np.diag([.01,.01,.01,.2,.35,.35])+2*np.outer([0,0,0,0,1,1],[0,0,0,0,1,1])
    wt = np.ones_like(z)
    for _ in range(4):
        beta = np.linalg.solve((F.T*wt)@F+prior,(F.T*wt)@z)
        wt = 1/(1+((z-F@beta)/.075)**2)
    corr = np.exp(-(basis@beta)).astype('f')
    a = obs*corr
    # Local signal variance for magnitude denoising.
    filt = lambda x: gaussian_filter(x,.86,mode='constant')
    avg = filt(a)/np.maximum(filt(m.astype('f')),.1)
    var = filt(a*a)/np.maximum(filt(m.astype('f')),.1)-avg*avg
    shrink = np.minimum(.86,.90*(sd*corr)**2/np.maximum(var,1.e-6))
    result.append((a+shrink*(avg-a))*m)
return torch.from_numpy(np.stack(result))[:,None].clamp(0,1)
''')

install('runner.py', '''
import numpy as np
from scipy.ndimage import gaussian_filter
d = self.diffusion
col = lambda x: x[step,None,None,None]
mix = col(d.mu_x0)
unmixed = (xt-col(d.mu_x1)*x1)/mix
err = col(d.std_sb)*scale/mix
result = []
for obs, a, b, p, m, se, ref, sd in zip(*[z[:,0].numpy() for z in (x1, clean, unmixed, pet, body, err)],table.numpy(),sigma.numpy()):
    A,B,P = ref.T[:,:,None,None]
    filt = lambda z,s=.72: gaussian_filter(z,s,axes=(-2,-1),mode='constant',truncate=3)
    mm = m.astype('f')
    mass = np.maximum(filt(mm),.25)
    core = (a/mass).clip(0,1)
    # Local metabolic evidence. Hot normal tissue is an allowed outlier.
    uptake = filt(p,1)
    hot = ((uptake-.34)/.20).clip(0,1)
    prior = -np.minimum(2.2, .5*((uptake-P)/.12)**2)
    prior[-1] = -6.5+5.5*hot
    prior[0] += 1.2*(mass<.96)
    se2 = se**2+.025**2
    norm = lambda logits: np.exp(np.clip(logits-logits.max(0),-35,0))
    def posterior(cost):
        w = norm(cost)
        return w*(mm/np.maximum(w.sum(0),1.e-8))
    # Multi-scale context initializes tissue fractions.
    ac = filt(a,1)/np.maximum(filt(mm,1),.2)
    bc = filt(b*mm,1)/np.maximum(filt(mm,1),.2)
    w = posterior(prior-.5*((A-core)/.051)**2-.5*((B-bc)/(.041+.31*se))**2
                  -.5*((A-ac)/.10)**2)
    project = lambda w,c: (w*c).sum(0)
    var_a = (.022+sd*.55)**2
    # Backproject both residual fields through the MR resolution operator.
    # Re-evaluate local counterfactual costs with a spatial coherence prior.
    for it in range(10):
        u,v = project(w,A),project(w,B)
        da = filt(a-mm*filt(u))
        db = filt((b-filt(v))*mm/se2)
        near = filt(w,.93)
        du,dv = A-u,B-v
        grad = du*(da/var_a)+dv*db
        curve = du**2/var_a+dv**2/se2
        logits = .65*prior + 3.2*near + 1.3*grad - .148*curve
        logits -= .5*((core-A)/.095)**2
        logits[-1] += np.clip(1.6*(bc-.63)/(se**2+.02),-3.,2.)
        w = .66*w+.34*posterior(logits)
    pred = filt(project(w,B))
    pred += .17*filt((b-pred)*mm,1)*np.minimum(1,(.12/se)**2)
    result.append(pred*mm)
target = torch.from_numpy(np.stack(result))[:,None].float().clamp(0,1)
return (xt-target)/d.get_std_fwd(step,xt.shape[1:])
''')
PY
