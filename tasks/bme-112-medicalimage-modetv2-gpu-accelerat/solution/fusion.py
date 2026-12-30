import torch
import torch.nn as nn
import torch.nn.functional as F
from operators import SpatialTransformer, VecInt


def avg(x, k=3):
    if min(x.shape[2:]) < k:
        k = 3
    return F.avg_pool3d(x,k,1,k//2,count_include_pad=False)


def solve_local(a,b,factor):
    # Local gain compensation, symmetric linearization, bounded influence.
    gain = (avg(a*b,5)+.016)/(avg(b*b,5)+.016)
    r = a-b*gain.clamp(.72,1.38)
    g = torch.cat(torch.gradient((a+b)*.5,dim=(2,3,4)),1)
    wt = 1/(1+(r/(.085 if factor==1 else .16)).square())
    x,y,z = g.chunk(3,1)
    ata = torch.cat([x*x,x*y,x*z,y*y,y*z,z*z],1)
    stats = avg(avg(torch.cat((ata, g*r),1)*wt,5 if factor==1 else 3))
    a,b,c,d,e,f,u,v,w = stats.chunk(9,1)
    damping = {4:.0014,2:.00065,1:.00027}[factor]
    a,d,f = a+damping,d+damping,f+damping
    A,B,C,D,E,G = d*f-e*e,c*e-b*f,b*e-c*d,a*f-c*c,b*c-a*e,a*d-b*b
    dv = torch.cat((A*u+B*v+C*w,B*u+D*v+E*w,C*u+E*v+G*w),1)/(A*a+B*b+C*c)
    return dv


class RegHead(nn.Module):
    def __init__(self, in_channels, channels):
        super().__init__()

    def forward(self, modes, fixed, warped, flow, spacing, factor, step):
        if step == 0:
            self.pull = SpatialTransformer(fixed.shape[2:]).to(flow.device)
            # Match the intensity distributions using robust quantile knots.
            flat = fixed.flatten(1)
            knots = torch.quantile(flat, torch.linspace(.02,.98,49,device=flow.device),dim=1).T.contiguous()
            ref = knots.mean(0)
            idx = torch.searchsorted(knots,flat).clamp(1,knots.size(1)-1)
            low = knots.gather(1,idx-1)
            frac = ((flat-low)/(knots.gather(1,idx)-low).clamp_min(.001)).clamp(-1,2)
            self.calibrated = torch.lerp(ref[idx-1],ref[idx],frac).view_as(fixed)
        fixed = self.calibrated
        warped = self.pull(fixed.flip(0),flow)
        def back(x):
            return self.pull(x.flip(0),flow)
        cycle = flow+back(flow)
        if step == 4:
            # Separable smoothing spline with free endpoints.
            target = flow
            for dim, n in enumerate(flow.shape[2:], 2):
                # Factor these small, stiff systems in double precision on CPU.
                eye = torch.eye(n, dtype=torch.float64, device="cpu")
                curvature = eye.diff(n=2, dim=0)
                filt = torch.linalg.inv(eye + 800 * (curvature.T @ curvature))
                filt = filt.to(flow)
                target = (target.movedim(dim,-1) @ filt).movedim(-1,dim)
            for _ in range(5):
                target = target - .48*(target+self.pull(target.flip(0),target))
            # Convert the desired composed map into a stationary increment.
            integrate = VecInt(flow.shape[2:], nsteps=5).to(flow.device)
            update = target-flow
            for _ in range(6):
                w = integrate(update)
                update = update + (target-w-self.pull(flow,w))
            return update
        if factor == 4 and step == 0:
            a,b = modes.chunk(2,1)
            support = (fixed+warped).clamp(0,.55)
            vote = (.64*a+.36*b)*support
            mu = vote.sum((2,3,4),keepdim=True)/support.sum((2,3,4),keepdim=True).clamp_min(.01)
            # Check the capture distance of the global consensus direction.
            # Large displacements saturate the local window.
            axis = (mu-mu.flip(0))*.5
            scales = torch.arange(0,6.1,.25,device=mu.device)
            shifts = axis[None]*scales[:,None,None,None,None,None]
            shifts = shifts.expand(-1,*flow.shape)
            cand = self.pull(warped.repeat(len(scales),1,1,1,1),
                             shifts.flatten(0,1)).view(len(scales),*fixed.shape)
            score = ((fixed-cand).square()+.001).sqrt().mean((1,2,3,4,5))
            return shifts.index_select(0,score.argmin().view(1))[0] + .22*avg(avg(vote))
        v = solve_local(fixed,warped,factor)
        if step == 0 or factor == 4:
            # Use local patch votes for larger residuals outside the linear regime.
            a,b = modes.chunk(2,1)
            vote = avg((.58*a+.42*b) * (fixed+warped).clamp(max=1))
            gate = (vote.square().sum(1,True)*2).clamp(.1,.5)
            v = v*(1-gate)+vote*gate
        v = (v-back(v))*.5
        strength = {4:.19,2:.12,1:.16}[factor]
        v = 1.45*avg(v)+strength*(avg(flow)-flow)
        if factor < 4:
            error = flow - avg(flow)
            v -= .55*(error - avg(error))
        return v - .43*cycle
