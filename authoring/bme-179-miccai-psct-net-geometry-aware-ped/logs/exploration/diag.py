import torch
from torch import nn
from torch.autograd import Function


class DRRBackProject(Function):
    @staticmethod
    def forward(ctx, projection, camera):
        ctx.camera = camera
        length = camera(projection.new_ones((1, camera.n, camera.n, camera.n)))
        inv = torch.where(length > 1e-3, length.reciprocal(), 0.)
        ctx.save_for_backward(inv)
        return camera.adjoint(projection * inv)

    @staticmethod
    def backward(ctx, grad_volume):
        return ctx.camera(grad_volume) * ctx.saved_tensors[0], None


class Backprojector(nn.Module):
    def __init__(self, camera):
        super().__init__()
        self.camera = camera

    def backproj(self, xray, view):
        z = torch.zeros_like(xray)
        pair = torch.stack((xray,z) if view == 0 else (z,xray), 1)
        return DRRBackProject.apply(pair, self.camera)

    def forward(self, xray_1, xray_2):
        vol_in_1 = self.backproj(xray_1, 0)
        vol_in_2 = self.backproj(xray_2, 1)
        bp_vol = (vol_in_1 + vol_in_2) / 2
        return bp_vol

    def refine(self, prior, data, valid, atlas, modes, sigma):
        cam = self.camera
        d = cam.d
        base = cam(atlas[None])[0]
        design = cam(modes)
        # Start with a global exposure correction from fused tissue measurements.
        region = atlas > .3
        obs = prior[0,region].sum()
        est = self((base*valid)[:1], (base*valid)[1:])[0,region].sum()
        gain = (obs/est*1.16).clamp(.87,1.1)
        states = [Frame(base[v], data[v], valid[v], gain, sigma) for v in range(2)]
        weights = atlas.new_zeros(len(modes))
        # Shared anatomy, independent detector parameters.
        for step in range(17):
            cols = len(weights)
            H = atlas.new_zeros((cols+2*states[0].size,)*2)
            rhs = H[0].clone()
            for v,state in enumerate(states):
                state.add_system(design[:,v], weights, H, rhs, cols+v*state.size, step)
            # Gaussian core plus sparse uncertain cortical openings.
            noise = sigma**2 * (1.4 if step < 4 else .78)
            prec = torch.full_like(weights, noise/.20**2)
            prec[:28] = noise/.85**2
            center = weights.new_full(weights.shape,.05)
            center[:28] = 0
            if step >= 5:
                prec[28:] = penalty
                center[28:] = mean
            H.diagonal()[:cols] += prec
            rhs[:cols] += prec*(center-weights)
            if step >= 4:
                inv = torch.linalg.inv_ex(H)[0]
                delta = inv@rhs
                # Remove the site's own prior from the joint marginal.
                diagonal = inv.diagonal()[28:cols].reciprocal()
                info = (diagonal-prec[28:]).clamp_min(.1)
                cavity = ((weights[28:]+delta[28:cols])*diagonal-prec[28:]*center[28:])/info
                var = noise/info
                spread = var+.105**2
                odds = -2.46+.5*((var/spread).log()+cavity.square()/var-(cavity-.65).square()/spread)
                prob = (odds*1.12).sigmoid()
                loc = (.65*var+.105**2*cavity)/spread
                post = prob*loc
                unc = (prob*(.105**2*var/spread+(1-prob)*loc.square())).clamp_min(.00003)
                penalty = (noise/unc-info).clamp(min=1.,max=3500)
                mean = (post + info*(post-cavity)/penalty).clamp(-2,2)
                if step == 16:
                    delta[28:cols] = post-weights[28:]
            else:
                delta = torch.linalg.solve_ex(H, rhs)[0]
            weights.add_(delta[:cols])
            weights[:28].clamp_(-2.,2.)
            weights[28:].clamp_(0,.87)
            for state,update in zip(states,delta[cols:].chunk(2)):
                state.update(update)
        for st in states: print(st.shift, st.x[:5].cpu().numpy().round(3),end=" ")
        print("active",int((weights[28:]>.3).sum()))
        return (atlas+(weights@modes.flatten(1)).view_as(atlas)).clamp_(0,1)


class Frame:
    def __init__(self,base,y,valid,gain,sigma):
        self.base,self.y,self.mask,self.sigma = base,y,valid,sigma
        d = len(y)
        self.d = d
        self.size = 5+2*d
        self.x = y.new_zeros(self.size)
        self.x[0], self.x[1], self.x[2] = gain, .017, .31
        self.shift = (0,0)
        self.signs = (1,1)
        self.candidates = [(a,b) for a in range(-5,6) for b in range(-5,6) if max(abs(a),abs(b))>=3]
        eye = torch.eye(d,device=y.device)
        self.bias = torch.cat((eye[:,:,None].expand(-1,-1,d),eye[:,None,:].expand(-1,d,-1)))
        self.penalty = y.new_full((self.size,), (sigma/.32)**2)
        self.penalty[:5] = y.new_tensor([sigma/.045,sigma/.009,sigma/.1,sigma/.5,sigma/.5]).square()
        self.center = torch.zeros_like(self.x)
        self.center[:3] = y.new_tensor([1.,.017,.31])

    def update(self,delta):
        self.x += delta
        self.x[0].clamp_(.89,1.11)
        self.x[1].clamp_(.004,.04)
        self.x[2].clamp_(.17,.49)
        self.x[3:5].clamp_(-.8,.8)
        self.signs = tuple(1 if t>=0 else -1 for t in self.x[3:5].tolist())

    def primary(self,x):
        r,c = self.signs
        z = x.lerp(x.roll(r,-2),self.x[3].abs())
        return z.lerp(z.roll(c,-1),self.x[4].abs())

    def ghost(self,x):
        return x.roll(self.shift,(-2,-1))

    def add_system(self,B,w,H,rhs,start,step):
        d = self.d
        gain,k,mix,ar,ac = self.x[:5]
        p = self.base+(w@B.flatten(1)).view(d,d)
        f = (1+k*p).reciprocal()
        q = gain*p*f
        obs = self.y-self.x[5:5+d,None]-self.x[None,5+d:]
        primary = self.primary(q)
        if step in (0,2,5,9):
            trials = torch.stack([q.roll(s,(0,1)) for s in self.candidates])
            errors = obs-primary.lerp(trials,mix)
            # Profile stripe offsets independently for each ghost hypothesis.
            z = errors.clamp(-2,2)*self.mask
            errors -= z.sum(1,keepdim=True)/(self.mask.sum(0)+4)
            z = errors.clamp(-2,2)*self.mask
            errors -= z.sum(2,keepdim=True)/(self.mask.sum(1)[:,None]+4)
            cost = ((1+(errors/(self.sigma*2.5)).square()).log()*self.mask).sum((1,2))
            self.shift = self.candidates[int(cost.argmin())]
        ghost = self.ghost(q)
        e = obs-primary.lerp(ghost,mix)
        r,c = self.signs
        other = q.lerp(q.roll(c,1),ac.abs())
        dr = (other.roll(r,0)-other)*r
        other = q.lerp(q.roll(r,0),ar.abs())
        dc = (other.roll(c,1)-other)*c
        dx = torch.stack((ghost-primary,(1-mix)*dr,(1-mix)*dc))
        derivatives = torch.cat((B*(gain*f.square()), (p*f)[None], (-q*p*f)[None]))
        warped = self.primary(derivatives).lerp(self.ghost(derivatives),mix)
        J = torch.cat((warped,dx,self.bias)).flatten(1)
        scale = self.sigma * (3.5 if step<2 else 2.)
        if step<6:
            robust = (scale/e.abs()).clamp(max=1)
        else:
            robust = (1+(e/(3.25*self.sigma)).square()).reciprocal().square()
        JW = J*(self.mask*robust).flatten()
        G = JW@J.T
        b = JW@e.flatten()
        n = len(w)
        part = slice(start,start+self.size)
        H[:n,:n] += G[:n,:n]
        H[part,:n] = G[n:,:n]
        H[:n,part] = G[:n,n:]
        H[part,part] = G[n:,n:]
        H[part,part].diagonal().add_(self.penalty)
        rhs[:n] += b[:n]
        rhs[part] = b[n:]+self.penalty*(self.center-self.x)
