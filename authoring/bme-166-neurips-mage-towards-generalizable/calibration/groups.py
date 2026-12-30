import numpy as np
from scipy.special import ndtr


def array(x):
    return x.detach().numpy()


def normalize(x, layer):
    d = x-x.mean(1,keepdims=True)
    inv = (np.mean(d*d,axis=1,keepdims=True)+layer.eps)**(-.5)
    z = d*inv
    gain = array(layer.weight)
    return z*gain+array(layer.bias), (z, inv*gain)


def reverse(a, saved):
    z, slope = saved
    a = a*slope[:,None,:]
    return a-a.mean(2,keepdims=True)-(a@z[:,:,None])*z[:,None,:]/z.shape[1]


class Packet:
    """Linearize one transmission scale with reverse accumulation of selected rows."""
    def __init__(self, model, i, indices, target, sigma):
        self.p = model.patch_sizes[i]
        self.k = len(indices)
        self.sd = sigma
        layer = model.patch_embedding_list[i]
        self.conv = layer.temporal_conv
        a,b = layer.to_dmodel[:2]
        self.w = array(a.weight)
        self.b = array(a.bias)
        self.norm = b
        s = layer.spectral_proj[0]
        self.spec = array(s.weight)[indices].copy()
        self.ids = indices
        bias = array(s.bias)+array(model.scale_embeds[i])+array(model.channel_embeds)
        self.y = (target-bias[:,indices][None,:,None,:]).reshape(-1,200//self.p,self.k)
        freq = np.arange(self.p//2+1)
        arg = np.outer(freq,np.arange(self.p))*(2*np.pi/self.p)
        self.cs = np.cos(arg).astype('f')/self.p
        self.sn = -np.sin(arg).astype('f')/self.p

    def linear(self, data, missing, part):
        x = data.reshape(-1,self.p)
        h = x
        cache = []
        for j in range(0,9,3):
            kernel,norm = self.conv[j:j+2]
            a,b,c = array(kernel.weight).ravel()
            m = h*b+array(kernel.bias)
            m[:,1:] += a*h[:,:-1]
            m[:,:-1] += c*h[:,1:]
            v, saved = normalize(m,norm)
            phi = ndtr(v)
            h = v*phi
            cache.append((a,b,c,saved,phi+v*.39894228*np.exp(-.5*v*v)))
        z, saved = normalize(h@self.w.T+self.b, self.norm)
        re,im = x@self.cs.T, x@self.sn.T
        mag = np.hypot(re,im)
        res = z[:,self.ids] + mag@self.spec.T-self.y[part].reshape(-1,self.k)
        # LayerNorm Jacobian restricted to the surviving coordinates.
        u,g = saved
        j = self.w[self.ids]-self.w.mean(0)-u[:,self.ids,None]*(u@self.w)[:,None,:]/64
        j *= g[:,self.ids,None]
        for a,b,c,s,gelu in reversed(cache):
            j = reverse(j*gelu[:,None,:],s)
            m = b*j
            m[:,:,1:] += c*j[:,:,:-1]
            m[:,:,:-1] += a*j[:,:,1:]
            j = m
        inv = 1/np.maximum(1e-7,mag)
        j += (self.spec*(re*inv)[:,None,:])@self.cs
        j += (self.spec*(im*inv)[:,None,:])@self.sn
        positions = missing.reshape(-1,self.p*2//5) % self.p
        return res, j[np.arange(len(j))[:,None],:,positions].transpose(0,2,1)


def recover(model, received, indices, side, sigma):
    blocks = received.reshape(-1,200)
    packets = [Packet(model,i,*items) for i,items in enumerate(zip(indices,side,sigma))]
    out = np.nan_to_num(blocks)
    # Smoothness precision over one second, weak level anchor.
    eye = np.eye(200,dtype='f')
    d1,d2,d4 = (np.diff(eye,n=k,axis=0) for k in (1,2,4))
    precision = eye + 3*d1.T@d1 + 12*d2.T@d2 + 6*d4.T@d4
    for start in range(0,len(blocks),64):
        part = slice(start,start+64)
        x = out[part]
        n = len(x)
        ii = np.arange(n)[:,None]
        missing = np.where(np.isnan(blocks[part]))[1].reshape(n,-1)
        P = precision[missing[:,:,None],missing[:,None,:]]
        base = (x@precision)[ii,missing]
        x[ii,missing] = np.linalg.solve(P,-base[...,None])[...,0]
        for cutoff,prior in [(38,20),(24,12),(14,7),(10,4),(7,2),(5,1),(4,1)]+[(3,1)]*6:
            A = P*prior
            b = (base+(P@x[ii,missing,None])[...,0])*prior
            for packet in packets:
                r,j = packet.linear(x,missing,part)
                group = (r.reshape(len(r),-1,4)**2).mean(-1)
                weight = np.repeat(1/(packet.sd**2+group/cutoff**2),4,axis=1)
                jt = (j*weight[:,:,None]).transpose(0,2,1)
                count = 200//packet.p
                width = 80//count
                gram = (jt@j).reshape(n,count,width,width)
                for l in range(count):
                    sl = slice(l*width,(l+1)*width)
                    A[:,sl,sl] += gram[:,l]
                b += (jt@r[:,:,None]).reshape(n,-1)
            delta = np.linalg.solve(A,b[...,None])[...,0]
            x[ii,missing] -= delta
    return out.reshape(received.shape)
