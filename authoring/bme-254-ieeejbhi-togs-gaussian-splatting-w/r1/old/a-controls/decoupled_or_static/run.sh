#!/bin/bash
set -eu
cd /workspace
cat > adjoint.cpp <<'SOURCE'
#include <algorithm>
#include <cmath>
#include <vector>

// Unit-emissivity transmittance; store only supported conic samples.
struct Tap {int i,j; double opacity, radius, dx,dy;};
extern "C" double evaluate(int F,int H,int N,int B,int G,const double *geometry,
    const double *image,const int *branch,const double *alpha,const double *radius,
    const double *shift,const double *bias,double delta,
    double *da,double *dr,double *ds,double *db) {
    double value=0;
    std::vector<Tap> cache;
    cache.reserve(N*128);
    std::vector<double> trans(H*H);
    for(int f=0;f<F;++f) {
        std::fill(trans.begin(),trans.end(),1.);
        cache.clear();
        for(int i=0;i<N;++i,geometry+=8) {
            double r=radius[branch[i]], x=geometry[0]+shift[2*f], y=geometry[1]+shift[2*f+1];
            double a=geometry[2]+r*r*geometry[5], b=geometry[3]+r*r*geometry[6],
                   c=geometry[4]+r*r*geometry[7], id=1/(a*c-b*b);
            double sx=sqrt(25*a), sy=sqrt(25*c);
            for(int v=std::max(0,int(ceil(y-sy)));v<=std::min(H-1,int(floor(y+sy)));++v)
            for(int u=std::max(0,int(ceil(x-sx)));u<=std::min(H-1,int(floor(x+sx)));++u) {
                double du=u-x,dv=v-y, gx=(c*du-b*dv)*id,gy=(a*dv-b*du)*id;
                double q=gx*du+gy*dv;
                if(q>25) continue;
                double w=exp(-.5*q),s=w*alpha[i];
                int j=v*H+u;
                trans[j]*=1-s;
                double dw=r*(gx*gx*geometry[5]+2*gx*gy*geometry[6]+gy*gy*geometry[7]);
                cache.push_back({i,j,w/(1-s),s*dw/(1-s),s*gx/(1-s),s*gy/(1-s)});
            }
        }
        for(int j=0;j<H*H;++j) {
            double x=(j%H)*(G-1.)/(H-1),y=(j/H)*(G-1.)/(H-1);
            int a=std::min(G-2,int(x)),b=std::min(G-2,int(y)),k=b*G+a;
            x-=a;y-=b;
            double bg=(1-y)*((1-x)*bias[k]+x*bias[k+1])+y*((1-x)*bias[k+G]+x*bias[k+G+1]);
            double e=1-trans[j]+bg-image[j],t=sqrt(1+e*e/(delta*delta));
            value+=e*e/(1+t);
            double d=e/t;
            trans[j]*=d;
            db[k]+=(1-x)*(1-y)*d; db[k+1]+=x*(1-y)*d;
            db[k+G]+=(1-x)*y*d; db[k+G+1]+=x*y*d;
        }
        for(auto &p:cache) {
            double l=trans[p.j];
            da[p.i]+=l*p.opacity;
            dr[branch[p.i]]+=l*p.radius;
            ds[2*f]+=l*p.dx; ds[2*f+1]+=l*p.dy;
        }
        da+=N; alpha+=N; bias+=G*G; db+=G*G; image+=H*H;
    }
    return value;
}
SOURCE
sed -i '/^ *raise NotImplementedError/d' gaussian_renderer/__init__.py
cat >> gaussian_renderer/__init__.py <<'SOURCE'
    from pathlib import Path
    import ctypes as ct
    import subprocess
    import tempfile
    src = Path('/workspace/adjoint.cpp')
    if not hasattr(prepare,"kernel"):
        with tempfile.TemporaryDirectory() as tmp:
            lib = tmp + '/kernel.so'
            subprocess.run(['g++','-shared','-fPIC','-O3',str(src),'-o',lib],check=True)
            prepare.kernel = ct.CDLL(lib).evaluate
    prepare.kernel.restype = ct.c_double
    def pack(c):
        return c[..., [0,0,1], [0,1,1]]
    geometry = np.concatenate([uv, pack(axial), pack(radial)],axis=2)
    t = scan['time'] * (len(scan['knots'])-1)
    interpolation = np.maximum(0, 1-abs(t[:,None]-np.arange(len(scan['knots']))))
    return prepare.kernel, np.ascontiguousarray(geometry), interpolation
SOURCE
sed -i '/^ *raise NotImplementedError/d' scene/gaussian_model.py
cat >> scene/gaussian_model.py <<'SOURCE'
        import ctypes as ct
        from scipy.optimize import fmin_l_bfgs_b
        if not hasattr(type(self), "limits"):
            from threadpoolctl import threadpool_limits
            type(self).limits = threadpool_limits(1, user_api="blas")
        kernel, geometry, weights = state
        weights = np.ones((len(weights),1))
        image = np.ascontiguousarray(self.scan['image'])
        branch = self.scan['branch'].astype(np.int32)
        B = branch.max().item()+1
        N,K = len(self.get_xyz),1
        F,H,_ = image.shape
        G = 11
        # Column scaling compensates for the very different support of each variable.
        size = [N*K,B,2*F,F*G*G]
        scale = np.repeat([1.,.65,.72,.49],size)
        init = np.repeat([.09,1.,0.,0.],size) / scale
        lo = np.repeat([0.,.6,-2.,-.24],size)/scale
        hi = np.repeat([.8,1.4,2.,.24],size)/scale
        def unpack(x):
            p,r,s,b = np.split(x*scale,np.cumsum(size)[:-1])
            return p.reshape(N,K),r,s.reshape(F,2),b.reshape(F,G,G)

        def ptr(x):
            assert x.flags.c_contiguous
            return ct.c_void_p(x.ctypes.data)

        def loss(x,delta):
            p,r,s,b = unpack(x)
            alpha = np.ascontiguousarray(weights @ p.T + self.get_opacity.T)
            da,dr,ds,db = [np.zeros_like(z) for z in (alpha,r,s,b)]
            val = kernel(F,H,N,B,G,ptr(geometry),ptr(image),ptr(branch),
                         ptr(alpha),ptr(r),ptr(s),ptr(b),ct.c_double(delta),
                         ptr(da),ptr(dr),ptr(ds),ptr(db))
            dp = da.T @ weights
            def regularize(h,grad,lam):
                grad += lam*h
                return .5*lam*np.sum(h*h)
            val += regularize(r-1,dr,.045)
            val += regularize(s,ds,.003)
            val += regularize(b,db,1.6)
            def diff(z,dz,lam):
                d = z[1:]-z[:-1]
                dz[1:] += lam*d
                dz[:-1] -= lam*d
                return .5*lam*np.sum(d*d)
            val += diff(b.transpose(1,0,2),db.transpose(1,0,2),.65)
            val += diff(b.transpose(2,0,1),db.transpose(2,0,1),.65)
            val += diff(p.T,dp.T,.026)
            # Stabilize the spatial inverse without forcing the bolus to
            # arrive simultaneously along the segment.
            u = p.reshape(B,-1,K).transpose(1,0,2)
            g = dp.reshape(B,-1,K).transpose(1,0,2)
            val += diff(u,g,.56)
            d = np.diff(u,2,axis=0)
            wt = 2.8 / np.sqrt(1+(d/.052)**2)
            val += np.sum(2.8*d*d/(1+2.8/wt))
            g[:-2] += wt*d
            g[1:-1] -= 2*wt*d
            g[2:] += wt*d
            return val, np.concatenate([z.ravel() for z in (dp,dr,ds,db)])*scale

        for delta,it in ((.15,23),(.049,68)):
            init,_,_ = fmin_l_bfgs_b(loss,init,args=(delta,),bounds=list(zip(lo,hi)),
                                      maxiter=it,factr=1e5,m=8)
        p,r,s,_ = unpack(init)
        return np.repeat(p,len(self.scan["knots"]),axis=1),r,s
SOURCE
