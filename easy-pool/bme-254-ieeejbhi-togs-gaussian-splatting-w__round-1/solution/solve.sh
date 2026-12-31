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
    const double *shift,const double *bias,const double *response,double delta,
    double *da,double *dr,double *ds,double *db,double *dc) {
    double value=0;
    // Coarse-to-fine conic support, full tails in the final polish.
    double support = delta > .0505 ? 12. : (delta==.032 ? 16. : 25.);
    int M=H*H;
    // Retain conic Jacobians across detector history for the reverse sweep.
    static thread_local std::vector<std::vector<Tap>> jac;
    jac.resize(F);
    static thread_local std::vector<double> T, pred, err, blur;
    T.assign(F*M,1.);
    pred.resize((F+1)*M);
    std::fill_n(pred.begin(), M, 0.);
    err.resize(F*M);
    blur.resize(F*M);
    for(int f=0;f<F;++f) {
        double *trans = T.data()+f*M;
        auto &cache = jac[f];
        cache.clear();
        for(int i=0;i<N;++i,geometry+=8) {
            double r=radius[branch[i]], x=geometry[0]+shift[2*f], y=geometry[1]+shift[2*f+1];
            double a=geometry[2]+r*r*geometry[5], b=geometry[3]+r*r*geometry[6],
                   c=geometry[4]+r*r*geometry[7], id=1/(a*c-b*b);
            double sx=sqrt(support*a), sy=sqrt(support*c);
            for(int v=std::max(0,int(ceil(y-sy)));v<=std::min(H-1,int(floor(y+sy)));++v)
            for(int u=std::max(0,int(ceil(x-sx)));u<=std::min(H-1,int(floor(x+sx)));++u) {
                double du=u-x,dv=v-y, gx=(c*du-b*dv)*id,gy=(a*dv-b*du)*id;
                double q=gx*du+gy*dv;
                if(q>support) continue;
                double w=exp(-.5*q),s=w*alpha[i];
                int j=v*H+u;
                trans[j]*=1-s;
                double dw=r*(gx*gx*geometry[5]+2*gx*gy*geometry[6]+gy*gy*geometry[7]);
                double inv=1/(1-s), ratio=s*inv;
                cache.push_back({i,j,w*inv,ratio*dw,ratio*gx,ratio*gy});
            }
        }
        const double lag=response[2*f], trail=response[2*f+1];
        for(int j=0;j<M;++j) {
            int z=f*M+j;
            double spill=0.;
            if(j%H>=1) spill+=.45*(1-trans[j-1]);
            if(j%H>=2) spill+=.33*(1-trans[j-2]);
            if(j%H>=3) spill+=.22*(1-trans[j-3]);
            blur[z]=spill-(1-trans[j]);
            double mixed=1-trans[j]+trail*blur[z];
            pred[z+M]=mixed+lag*(pred[z]-mixed);
            double x=(j%H)*(G-1.)/(H-1),y=(j/H)*(G-1.)/(H-1);
            int a=std::min(G-2,int(x)),b=std::min(G-2,int(y)),k=b*G+a;
            x-=a;y-=b;
            double bg=(1-y)*((1-x)*bias[k]+x*bias[k+1])+y*((1-x)*bias[k+G]+x*bias[k+G+1]);
            double e=pred[z+M]+bg-image[j],t=sqrt(1+e*e/(delta*delta));
            value+=e*e/(1+t);
            double d=e/t;
            err[z]=d;
            db[k]+=(1-x)*(1-y)*d; db[k+1]+=x*(1-y)*d;
            db[k+G]+=(1-x)*y*d; db[k+G+1]+=x*y*d;
        }
        alpha+=N; bias+=G*G; db+=G*G; image+=M;
    }
    std::vector<double> dI(M);
    for(int f=F-1;f>=0;--f) {
        const double lag=response[2*f], trail=response[2*f+1];
        double *trans=T.data()+f*M;
        std::fill(dI.begin(),dI.end(),0.);
        for(int j=0;j<M;++j) {
            int z=f*M+j;
            double mixed=1-trans[j]+trail*blur[z];
            dc[2*f]+=err[z]*(pred[z]-mixed);
            if(f>0) err[z-M]+=lag*err[z];
            double l=err[z]*(1-lag);
            dc[2*f+1]+=l*blur[z];
            dI[j]+=l*(1-trail);
            if(j%H>=1) dI[j-1]+=.45*l*trail;
            if(j%H>=2) dI[j-2]+=.33*l*trail;
            if(j%H>=3) dI[j-3]+=.22*l*trail;
        }
        for(auto &p:jac[f]) {
            double l=trans[p.j]*dI[p.j];
            da[f*N+p.i]+=l*p.opacity;
            dr[branch[p.i]]+=l*p.radius;
            ds[2*f]+=l*p.dx; ds[2*f+1]+=l*p.dy;
        }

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
            subprocess.run(['g++','-shared','-fPIC','-O3','-ffast-math',str(src),'-o',lib],check=True)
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
        image = np.ascontiguousarray(self.scan['image'])
        branch = self.scan['branch'].astype(np.int32)
        B = branch.max().item()+1
        N,K = self.get_time_opacity.shape
        F,H,_ = image.shape
        G = 11
        # Column scaling compensates for the very different support of each variable.
        C = F
        size = [N*K,B,2*F,F*G*G,2*C]
        scale = np.repeat([1.,.93,.72,.45,.42/np.sqrt(F/C)],size)
        # Low-contrast exposures give much less translation curvature.
        peak = np.quantile(image,.985,axis=(1,2))
        scale[N*K+B:N*K+B+2*F] = np.repeat(np.clip(.30/np.maximum(peak,.06),.58,3.7),2)
        init = np.repeat([.09,1.,0.,0.,.22],size) / scale
        lo = np.repeat([0.,.6,-2.,-.24,.02],size)/scale
        hi = np.repeat([.8,1.4,2.,.24,.46],size)/scale
        def unpack(x):
            p,r,s,b,c = np.split(x*scale,np.cumsum(size)[:-1])
            return p.reshape(N,K),r,s.reshape(F,2),b.reshape(F,G,G),c.reshape(C,2)

        def ptr(x):
            assert x.flags.c_contiguous
            return ct.c_void_p(x.ctypes.data)

        def passage(table):
            # Branchwise variable projection. Profile out one amplitude per
            # point, solve the small damped systems together for all segments.
            y = table.reshape(B,-1,K)
            x = np.linspace(-.5,.5,y.shape[1])[:,None]
            t = self.scan['knots']
            start = np.tile([0.,.1,.14,.08,1.25,.1,.37],(B,1))
            start[:,0] = y.mean(1).argmax(1)/(K-1)
            prior = .026 / np.array([.2,.13,.07,.23,.32,.10,.16])
            def model(q):
                mu,delay,sigma,growth,ratio,late,lag = np.moveaxis(q,-1,0)[...,None,None]
                dt = t - (mu+x*delay)
                z = dt/(sigma*(1+x*growth))
                pulse = np.exp(-.5*(z/np.where(z<0,1.,ratio))**2)
                pulse += late*np.exp(-.5*((dt-lag)/(1.5*sigma))**2)
                a = np.sum(pulse*y,axis=-1)/np.sum(pulse*pulse,axis=-1)
                return pulse*a[...,None]
            def residual(q):
                e = (model(q)-y).reshape(*q.shape[:-1],-1)
                return np.concatenate([e,(q-start)*prior],axis=-1)
            q = start.copy()
            damping = np.full(B,.06)
            for _ in range(10):
                e = residual(q)
                J = (residual(q[None]+1e-5*np.eye(7)[:,None])-e).transpose(1,0,2)*1e5
                Hs = J @ J.swapaxes(1,2) + damping[:,None,None]*np.eye(7)
                step = np.linalg.solve(Hs,J @ e[...,None])[...,0]
                trial = np.clip(q-step,[-.01,-.32,.052,-.4,.75,0.,.16],
                                [1.01,.42,.32,.6,2.,.4,.75])
                accept = (residual(trial)**2).sum(1)<(e**2).sum(1)
                damping *= np.where(accept,.4,6.)
                q[accept] = trial[accept]
            # Permit a second front. Use residual temporal coherence along
            # each branch to distinguish it from isolated fitting noise.
            fitted = model(q)
            residuals = y-fitted
            U,D,V = np.linalg.svd(residuals,full_matrices=False)
            energy = np.maximum(D**2 - .123**2,0.)/(D**2+1e-10)
            smooth = (U * (D*energy)[:,None,:]) @ V
            return np.maximum(fitted+smooth,0.).reshape(N,K)

        target = None
        def loss(x,delta):
            p,r,s,b,c = unpack(x)
            resp = np.repeat(c,F//C,axis=0)
            dc = np.zeros_like(resp)
            alpha = np.ascontiguousarray(weights @ p.T + self.get_opacity.T)
            da,dr,ds,db = [np.zeros_like(z) for z in (alpha,r,s,b)]
            val = kernel(F,H,N,B,G,ptr(geometry),ptr(image),ptr(branch),
                         ptr(alpha),ptr(r),ptr(s),ptr(b),ptr(resp),ct.c_double(delta),
                         ptr(da),ptr(dr),ptr(ds),ptr(db),ptr(dc))
            dp = da.T @ weights
            def regularize(h,grad,lam):
                grad += lam*h
                return .5*lam*np.sum(h*h)
            dc = dc.reshape(C,-1,2).sum(axis=1)
            val += regularize(c-.225,dc,.055)
            # Robust variation prior admits changes in either readout channel.
            h = np.diff(c,axis=0)
            strength = np.array([.039,.038])
            root = np.sqrt(h*h+.016**2)
            val += np.sum(strength*root)
            dc[1:] += strength*h/root
            dc[:-1] -= strength*h/root
            val += regularize(r-1,dr,.026)
            val += regularize(s,ds,.003)
            val += regularize(b,db,1.6)
            def diff(z,dz,lam):
                d = z[1:]-z[:-1]
                dz[1:] += lam*d
                dz[:-1] -= lam*d
                return .5*lam*np.sum(d*d)
            val += diff(b.transpose(1,0,2),db.transpose(1,0,2),.65)
            val += diff(b.transpose(2,0,1),db.transpose(2,0,1),.65)
            val += diff(p.T,dp.T,.013)
            # Stabilize the spatial inverse without forcing the bolus to
            # arrive simultaneously along the segment.
            u = p.reshape(B,-1,K).transpose(1,0,2)
            g = dp.reshape(B,-1,K).transpose(1,0,2)
            val += diff(u,g,.14)
            d = np.diff(u,2,axis=0)
            wt = 1.4 / np.sqrt(1+(d/.052)**2)
            val += np.sum(1.4*d*d/(1+1.4/wt))
            g[:-2] += wt*d
            g[1:-1] -= 2*wt*d
            g[2:] += wt*d
            if target is not None:
                val += regularize(p-target,dp,4.)
            return val, np.concatenate([z.ravel() for z in (dp,dr,ds,db,dc)])*scale

        for delta,it in ((.15,18),(.051,36),(.032,24),(.024,21)):
            if delta<.05:
                target = passage(unpack(init)[0])
            init,_,_ = fmin_l_bfgs_b(loss,init,args=(delta,),bounds=list(zip(lo,hi)),
                                      maxiter=it,factr=1e5,m=8)
        p,r,s,_,_ = unpack(init)
        return p,r,np.clip(s,-2.,2.)
SOURCE
