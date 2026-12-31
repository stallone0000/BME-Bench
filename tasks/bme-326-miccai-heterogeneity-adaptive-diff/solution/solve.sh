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
    # Shift-averaged local cosine shrinkage on the mass-normalized signal.
    from scipy.fft import dctn, idctn
    from numpy.lib.stride_tricks import sliding_window_view
    normalized = a/np.maximum(mass,.25)
    normalized[~m] = ref[0,0]
    blocks = sliding_window_view(np.pad(normalized,2,mode="edge"), (5,5))
    coeff = dctn(blocks,axes=(-2,-1),norm="ortho")
    shrink = np.maximum(0,1-2.45*(sd*corr[:,:,None,None])**2/(coeff**2+1.e-8))
    shrink[:,:,0,0] = 1
    blocks = idctn(coeff*shrink,axes=(-2,-1),norm="ortho")
    total = np.zeros((h+4,w+4),dtype='f')
    for i in range(5):
        for j in range(5):
            total[i:i+h,j:j+w] += blocks[:,:,i,j]
    result.append(total[2:-2,2:-2]*mass*.04*m)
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
    prior[-1] = -5.2+4.65*hot
    prior[0] += 1.2*(mass<.96)
    se2 = se**2+.025**2
    norm = lambda logits: np.exp(np.clip(logits-logits.max(0),-35,0))
    def posterior(cost):
        w = norm(cost)
        return w*(mm/np.maximum(w.sum(0),1.e-8))
    # Multi-scale context initializes tissue fractions.
    ac = filt(a,1)/np.maximum(filt(mm,1),.2)
    bc = filt(b*mm,1)/np.maximum(filt(mm,1),.2)
    w = posterior(prior-.5*((A-core)/.047)**2-.5*((B-bc)/(.041+.31*se))**2
                  -.5*((A-ac)/.10)**2)
    project = lambda w,c: (w*c).sum(0)
    var_a = (.019+sd*.50)**2
    # Backproject both residual fields through the MR resolution operator.
    # Re-evaluate local counterfactual costs with a spatial coherence prior.
    for it in range(8):
        u,v = project(w,A),project(w,B)
        da = filt(a-mm*filt(u))
        db = filt((b-filt(v))*mm/se2)
        near = filt(w,.93)
        du,dv = A-u,B-v
        grad = du*(da/var_a)+dv*db
        curve = du**2/var_a+dv**2/se2
        logits = .65*prior + 3.6*near + 1.16*grad - .145*curve
        logits -= .5*((core-A)/.095)**2
        logits[-1] += np.clip(1.65*(bc-.615)/(se**2+.02),-3.,2.)
        w = .66*w+.34*posterior(logits)
    pred = filt(project(w,B))
    pred += .17*filt((b-pred)*mm,1)*np.minimum(1,(.12/se)**2)
    result.append(pred*mm)
target = torch.from_numpy(np.stack(result))[:,None].float().clamp(0,1)
return (xt-target)/d.get_std_fwd(step,xt.shape[1:])
''')
PY
