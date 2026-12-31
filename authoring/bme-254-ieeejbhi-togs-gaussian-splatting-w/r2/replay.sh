cat > gaussian_renderer/reconstruction.cpp <<'EOF'
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <vector>

using Eigen::MatrixXd;
using Eigen::VectorXd;
using std::clamp;
using std::vector;

struct Patch {
    int x0, x1, y0, y1;
    vector<double> opacity, width;
};

struct Study {
    int f, n, k, h, m, branches, np, geom, size;
    const double *uv, *ax, *rad, *base, *time;
    const long *branch;
    vector<int> start, knot;
    vector<double> frac, clean, shifted, signal, pred, dx, dy, da, db, weight, left, right;
    vector<Patch> patches;
    vector<MatrixXd> blocks;
    vector<Eigen::LLT<MatrixXd>> factors;
    vector<VectorXd> blockInput, blockOutput;
    VectorXd diagonal;

    Study(int f, int n, int k, int h, int branches, const double* uv, const double* ax,
          const double* rad, const double* base, const double* time, const long* branch)
        : f(f), n(n), k(k), h(h), m(h*h), branches(branches), np(n*k), geom(np+branches),
          size(geom+4*f), uv(uv), ax(ax), rad(rad), base(base), time(time), branch(branch),
          start(branches+1), knot(f), frac(f), clean(f*m), shifted(f*m), signal(f*m),
          pred(f*m), dx(f*m), dy(f*m), da(f*m), db(f*m), weight(f*m), left(f*m), right(f*m),
          patches(f*n), blocks(branches+f), factors(branches+f),
          blockInput(branches), blockOutput(branches), diagonal(size) {
        for (int i=0; i<n; ++i) ++start[branch[i]+1];
        for (int b=0; b<branches; ++b) start[b+1] += start[b];
        for (int t=0; t<f; ++t) {
            double s = time[t]*(k-1);
            knot[t] = std::min(k-2, int(s));
            frac[t] = s-knot[t];
        }
    }

    void render(const double* x) {
        #pragma omp parallel for num_threads(2) schedule(static)
        for (int t=0; t<f; ++t) {
            auto trans = clean.data()+t*m;
            auto gx = dx.data()+t*m;
            auto gy = dy.data()+t*m;
            std::fill_n(trans, m, 1.);
            std::fill_n(gx, m, 0.);
            std::fill_n(gy, m, 0.);
            const double* g = x+geom+4*t;
            int lo = knot[t];
            double v = frac[t];
            for (int i=0; i<n; ++i) {
                int j=t*n+i;
                Patch& p = patches[j];
                double r=x[np+branch[i]], r2=r*r;
                const double* a=ax+4*j;
                const double* b=rad+4*j;
                double s=a[0]+r2*b[0], c=a[1]+r2*b[1], z=a[3]+r2*b[3];
                double det=s*z-c*c;
                double xx=z/det, xy=-c/det, yy=s/det;
                double cx=uv[2*j]+g[0], cy=uv[2*j+1]+g[1];
                double hx=5*std::sqrt(s), hy=5*std::sqrt(z);
                p.x0=clamp(int(std::ceil(cx-hx)), 0, h);
                p.x1=clamp(int(std::floor(cx+hx))+1, p.x0, h);
                p.y0=clamp(int(std::ceil(cy-hy)), 0, h);
                p.y1=clamp(int(std::floor(cy+hy))+1, p.y0, h);
                int area=(p.x1-p.x0)*(p.y1-p.y0);
                p.opacity.resize(area);
                p.width.resize(area);
                double alpha=base[i]+(1-v)*x[i*k+lo]+v*x[i*k+lo+1];
                int entry=0;
                for (int row=p.y0; row<p.y1; ++row) {
                    double hy0=row-cy;
                    for (int col=p.x0; col<p.x1; ++col, ++entry) {
                        int pix=row*h+col;
                        double hx0=col-cx;
                        double u=xx*hx0+xy*hy0, w=xy*hx0+yy*hy0;
                        double q=hx0*u+hy0*w;
                        double e=q<=25 ? std::exp(-.5*q) : 0.;
                        double cover=alpha*e;
                        double survival=1-cover;
                        trans[pix]*=survival;
                        double d=e/survival;
                        p.opacity[entry]=d;
                        p.width[entry]=alpha*d*r*(b[0]*u*u+2*b[1]*u*w+b[3]*w*w);
                        gx[pix]+=alpha*d*u;
                        gy[pix]+=alpha*d*w;
                    }
                }
            }
            for (int i=0; i<n; ++i) {
                Patch& p=patches[t*n+i];
                int entry=0;
                for (int row=p.y0; row<p.y1; ++row)
                    for (int col=p.x0; col<p.x1; ++col, ++entry) {
                        double s=trans[row*h+col];
                        p.opacity[entry]*=s;
                        p.width[entry]*=s;
                    }
            }
            for (int j=0; j<m; ++j) {
                gx[j]*=trans[j];
                gy[j]*=trans[j];
                trans[j]=1-trans[j];
            }
            for (int row=0; row<h; ++row) {
                const double* src=trans+row*h;
                for (int col=0; col<h; ++col) {
                    int j=t*m+row*h+col;
                    da[j]=trail(src,col)-src[col];
                    signal[j]=src[col]+g[2]*da[j];
                }
            }
        }
        for (int t=0; t<f; ++t) {
            double b=x[geom+4*t+3];
            for (int j=t*m; j<(t+1)*m; ++j) {
                double prev=t ? pred[j-m] : 0.;
                db[j]=prev-signal[j];
                pred[j]=signal[j]+b*db[j];
            }
        }
    }

    static double trail(const double* row, int col) {
        return (col>=1 ? .45*row[col-1] : 0.)+(col>=2 ? .33*row[col-2] : 0.)
            +(col>=3 ? .22*row[col-3] : 0.);
    }

    void forward(const double* x, const double* step) {
        #pragma omp parallel for num_threads(2) schedule(static)
        for (int t=0; t<f; ++t) {
            int off=t*m;
            const double* g=step+geom+4*t;
            for (int p=0; p<m; ++p) left[off+p]=g[0]*dx[off+p]+g[1]*dy[off+p];
            int lo=knot[t];
            double v=frac[t];
            for (int i=0; i<n; ++i) {
                const Patch& p=patches[t*n+i];
                double u=(1-v)*step[i*k+lo]+v*step[i*k+lo+1], w=step[np+branch[i]];
                int entry=0;
                for (int row=p.y0; row<p.y1; ++row)
                    for (int col=p.x0; col<p.x1; ++col, ++entry)
                        left[off+row*h+col]+=u*p.opacity[entry]+w*p.width[entry];
            }
            double a=x[geom+4*t+2], b=x[geom+4*t+3];
            for (int row=0; row<h; ++row) {
                int index=off+row*h;
                const double* src=left.data()+index;
                for (int col=0; col<h; ++col) {
                    int j=index+col;
                    right[j]=(1-b)*((1-a)*src[col]+a*trail(src,col)+g[2]*da[j])+g[3]*db[j];
                }
            }
        }
        for (int t=1; t<f; ++t) {
            double b=x[geom+4*t+3];
            for (int j=t*m; j<(t+1)*m; ++j) right[j]+=b*right[j-m];
        }
    }

    void adjoint(const double* x, const double* residual, double* out) {
        for (int t=f-1; t>=0; --t) {
            const double bNext=t+1<f ? x[geom+4*(t+1)+3] : 0.;
            for (int j=t*m; j<(t+1)*m; ++j)
                left[j]=weight[j]*residual[j]+(t+1<f ? bNext*left[j+m] : 0.);
        }
        std::fill_n(out, size, 0.);
        #pragma omp parallel num_threads(2)
        {
            VectorXd local=VectorXd::Zero(geom);
            #pragma omp for schedule(static)
            for (int t=0; t<f; ++t) {
                const double* g=x+geom+4*t;
                double* gout=out+geom+4*t;
                double* q=shifted.data()+t*m;
                double a=g[2], b=g[3];
                for (int row=0; row<h; ++row) {
                    int off=t*m+row*h;
                    const double* src=left.data()+off;
                    for (int col=0; col<h; ++col) {
                        int j=off+col;
                        double trailing=(col+1<h ? .45*src[col+1] : 0.)
                            +(col+2<h ? .33*src[col+2] : 0.)+(col+3<h ? .22*src[col+3] : 0.);
                        double u=(1-b)*((1-a)*src[col]+a*trailing);
                        q[row*h+col]=u;
                        gout[0]+=u*dx[j];
                        gout[1]+=u*dy[j];
                        gout[2]+=(1-b)*src[col]*da[j];
                        gout[3]+=src[col]*db[j];
                    }
                }
                int lo=knot[t];
                double v=frac[t];
                for (int i=0; i<n; ++i) {
                    const Patch& p=patches[t*n+i];
                    double s=0, r=0;
                    int entry=0;
                    for (int row=p.y0; row<p.y1; ++row)
                        for (int col=p.x0; col<p.x1; ++col, ++entry) {
                            double u=q[row*h+col];
                            s+=u*p.opacity[entry];
                            r+=u*p.width[entry];
                        }
                    local[i*k+lo]+=(1-v)*s;
                    local[i*k+lo+1]+=v*s;
                    local[np+branch[i]]+=r;
                }
            }
            #pragma omp critical
            Eigen::Map<VectorXd>(out,geom)+=local;
        }
    }

    void precompute(const double* x, const double* prior, const double* penalty) {
        #pragma omp parallel for num_threads(2) schedule(static)
        for (int b=0; b<branches; ++b) {
            int first=start[b], count=start[b+1]-first, last=count*k;
            MatrixXd& M=blocks[b];
            M=Eigen::Map<const MatrixXd>(prior+b*(last+1)*(last+1),last+1,last+1);
            for (int t=0; t<f; ++t) {
                double a=x[geom+4*t+2], stay=1-x[geom+4*t+3];
                double fac=stay*stay*(1-.65*a)/(1-.5*std::pow(1-stay,2));
                int lo=knot[t];
                double v=frac[t], u=1-v;
                double rr=0.;
                for (int i=0; i<count; ++i) {
                    const Patch& p=patches[t*n+first+i];
                    double ar=0.;
                    int ii=i*k+lo;
                    for (int j=0; j<count; ++j) {
                        const Patch& q=patches[t*n+first+j];
                        int x0=std::max(p.x0,q.x0), x1=std::min(p.x1,q.x1);
                        if (x1<=x0) continue;
                        double pp=0., pr=0., wr=0.;
                        int pw=p.x1-p.x0, qw=q.x1-q.x0;
                        for (int y=std::max(p.y0,q.y0); y<std::min(p.y1,q.y1); ++y) {
                            int pi=(y-p.y0)*pw+x0-p.x0;
                            int qi=(y-q.y0)*qw+x0-q.x0;
                            const double* w=weight.data()+t*m+y*h+x0;
                            for (int col=x0; col<x1; ++col, ++pi, ++qi, ++w) {
                                double a0=p.opacity[pi]*(*w);
                                pp+=a0*q.opacity[qi];
                                pr+=a0*q.width[qi];
                                wr+=p.width[pi]*(*w)*q.width[qi];
                            }
                        }
                        int jj=j*k+lo;
                        double s=fac*pp;
                        M(ii,jj)+=s*u*u;
                        M(ii+1,jj)+=s*v*u;
                        M(ii,jj+1)+=s*u*v;
                        M(ii+1,jj+1)+=s*v*v;
                        ar+=pr;
                        rr+=wr;
                    }
                    M(last,ii)+=fac*u*ar;
                    M(ii,last)+=fac*u*ar;
                    M(last,ii+1)+=fac*v*ar;
                    M(ii+1,last)+=fac*v*ar;
                }
                M(last,last)+=fac*rr;
            }
            diagonal.segment(first*k,last)=M.diagonal().head(last);
            diagonal[np+b]=M(last,last);
            factors[b].compute(M);
            blockInput[b].resize(last+1);
            blockOutput[b].resize(last+1);
        }
        for (int t=0; t<f; ++t) {
            Eigen::Matrix4d M=Eigen::Matrix4d::Zero();
            double a=x[geom+4*t+2], stay=1-x[geom+4*t+3];
            for (int row=0; row<h; ++row) {
                int off=t*m+row*h;
                for (int col=0; col<h; ++col) {
                    int j=off+col;
                    Eigen::Vector4d v(stay*((1-a)*dx[j]+a*trail(dx.data()+off,col)),
                                      stay*((1-a)*dy[j]+a*trail(dy.data()+off,col)),
                                      stay*da[j],db[j]);
                    M.noalias()+=weight[j]*(v*v.transpose());
                }
            }
            M.diagonal()+=Eigen::Map<const Eigen::Vector4d>(penalty+4*t);
            diagonal.segment<4>(geom+4*t)=M.diagonal();
            factors[branches+t].compute(M);
        }
    }

    void precondition(const double* v, double* out) {
        for (int b=0; b<branches; ++b) {
            int offset=start[b]*k, last=(start[b+1]-start[b])*k;
            auto& u=blockInput[b];
            u.head(last)=Eigen::Map<const VectorXd>(v+offset,last);
            u[last]=v[np+b];
            auto& r=blockOutput[b];
            r=factors[b].solve(u);
            Eigen::Map<VectorXd>(out+offset,last)=r.head(last);
            out[np+b]=r[last];
        }
        for (int t=0; t<f; ++t) {
            int i=geom+4*t;
            Eigen::Map<Eigen::Vector4d>(out+i)=factors[branches+t].solve(Eigen::Map<const Eigen::Vector4d>(v+i));
        }
    }
};

extern "C" {
Study* study_new(int f,int n,int k,int h,int b,const double* uv,const double* ax,
                 const double* rad,const double* base,const double* time,const long* branch) {
    return new Study(f,n,k,h,b,uv,ax,rad,base,time,branch);
}
void study_free(Study* s) { delete s; }
void study_render(Study* s,const double* x,double* pred) {
    s->render(x);
    std::copy(s->pred.begin(),s->pred.end(),pred);
}
void study_setup(Study* s,const double* x,const double* weight,const double* prior,
                 const double* penalty,double* diagonal) {
    std::copy_n(weight,s->f*s->m,s->weight.begin());
    s->precompute(x,prior,penalty);
    std::copy_n(s->diagonal.data(),s->size,diagonal);
}
void study_adjoint(Study* s,const double* x,const double* residual,double* out) {
    s->adjoint(x,residual,out);
}
void study_normal(Study* s,const double* x,const double* step,double* out) {
    s->forward(x,step);
    s->adjoint(x,s->right.data(),out);
}
void study_precondition(Study* s,const double* v,double* out) {
    s->precondition(v,out);
}
void line_votes(int angles,int pixels,int bins,const int* index,const double* frac,
                const double* image,const double* weight,double* sum,double* count) {
    for (int a=0; a<angles; ++a) {
        const int* row=index+a*pixels;
        const double* f=frac+a*pixels;
        double* s=sum+a*bins;
        double* c=count+a*bins;
        for (int j=0; j<pixels; ++j) {
            int i=row[j];
            double hi=f[j]*weight[j], lo=weight[j]-hi;
            s[i]+=lo*image[j];
            s[i+1]+=hi*image[j];
            c[i]+=lo;
            c[i+1]+=hi;
        }
    }
}
}
EOF
cat > gaussian_renderer/reconstruction.py <<'EOF'
"""Joint inverse model for a single rotational subtraction study."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, diags
from threadpoolctl import threadpool_limits


_POINTER = ct.c_void_p


def address(array):
    return array.ctypes.data


@lru_cache(maxsize=1)
def kernels():
    source = Path(__file__).with_suffix(".cpp")
    with tempfile.TemporaryDirectory(prefix="angiogram-") as folder:
        library = Path(folder) / "reconstruction.so"
        subprocess.run(
            ["g++", "-O3", "-DNDEBUG", "-fopenmp", "-std=c++17", "-shared",
             "-fPIC", "-I/usr/include/eigen3", str(source), "-o", str(library)],
            check=True, stdout=subprocess.DEVNULL,
        )
        lib = ct.CDLL(str(library))
    lib.study_new.argtypes = [ct.c_int]*5 + [_POINTER]*6
    lib.study_new.restype = _POINTER
    for name, count in (("study_free", 1), ("study_render", 3), ("study_setup", 6),
                        ("study_adjoint", 4), ("study_normal", 4), ("study_precondition", 3)):
        method = getattr(lib, name)
        method.argtypes = [_POINTER]*count
        method.restype = None
    lib.line_votes.argtypes = [ct.c_int]*3 + [_POINTER]*6
    lib.line_votes.restype = None
    return lib


class AdditiveArtifacts:
    """Profile out the broad field and fit narrow signed detector ridges."""

    def __init__(self, side):
        y, x = np.indices((side, side), dtype=np.float64).reshape(2, -1)
        self.x = x - (side-1)/2
        self.y = y - (side-1)/2
        self.side = side
        fx = (x+.5)/side
        fy = (y+.5)/side
        basis = [np.ones_like(x), 2*fx-1, 2*fy-1, (2*fx-1)*(2*fy-1)]
        penalty = [.02, .05, .05, .15]
        for i in range(9):
            for j in range(9):
                if 0 < i*i+j*j <= 64:
                    basis.append(np.cos(np.pi*i*fx)*np.cos(np.pi*j*fy))
                    penalty.append(.12*(i*i+j*j)**1.55)
        self.basis = np.column_stack(basis)
        self.penalty = np.array(penalty)
        self.angles = np.arange(90)*np.pi/90
        self.offset = side
        self.bins = 2*side+2
        distance = (np.cos(self.angles[:, None])*self.x
                    + np.sin(self.angles[:, None])*self.y + self.offset)
        self.index = np.ascontiguousarray(np.floor(distance), dtype=np.int32)
        self.frac = np.ascontiguousarray(distance-self.index)

    def background(self, image, weight, lines):
        basis = self.basis if not lines else np.column_stack((self.basis, *lines))
        penalty = self.penalty if not lines else np.r_[self.penalty, np.full(len(lines), .15)]
        weighted = basis.T * weight
        normal = weighted @ basis
        normal.flat[::len(normal)+1] += penalty
        coeff = solve(normal, weighted @ image, assume_a="pos", check_finite=False)
        return basis @ coeff

    def ridge(self, image, weight):
        accum = np.zeros((len(self.angles), self.bins))
        count = np.zeros_like(accum)
        kernels().line_votes(len(self.angles), len(image), self.bins,
                             address(self.index), address(self.frac), address(image),
                             address(weight), address(accum), address(count))
        smooth = gaussian_filter1d(accum, .65, axis=1)
        support = gaussian_filter1d(count, .65, axis=1)
        score = np.abs(smooth)/np.sqrt(np.maximum(support, 10))
        score[support < 9] = 0
        angle_id, bin_id = np.unravel_index(np.argmax(score), score.shape)
        angle = self.angles[angle_id]
        offset = bin_id-self.offset

        axis_score = 0.
        axis_line = None
        for coord in (self.x, self.y):
            pixel = (coord+(self.side-1)/2).astype(np.intp)
            norm = np.bincount(pixel, weights=weight)
            values = np.bincount(pixel, weights=weight*image)
            ranked = np.abs(values)/np.sqrt(np.maximum(norm, 12))
            index = np.argmax(ranked)
            if ranked[index] > axis_score:
                axis_score = ranked[index]
                axis_line = pixel == index
        if axis_score < .21 and score[angle_id, bin_id] < .18:
            return None

        def profile(params, gradient=False):
            theta, position, width = params
            c, s = np.cos(theta), np.sin(theta)
            d = (c*x + s*y - position)/width
            line = np.exp(-.5*d*d)
            if not gradient:
                return line
            derivatives = np.stack((line*d*(s*x-c*y)/width, line*d/width, line*d*d/width))
            den = (w*line) @ line + .12
            amplitude = (wy @ line)/den
            return -den*amplitude**2, -2*amplitude*(derivatives @ (wy-amplitude*w*line))

        near = np.abs(np.cos(angle)*self.x+np.sin(angle)*self.y-offset)<5.5
        x, y = self.x[near], self.y[near]
        w = weight[near]
        wy = w*image[near]
        solution = minimize(profile, [angle, offset, .68], args=(True,), jac=True,
                            method="L-BFGS-B",
                            bounds=[(angle-.060, angle+.060), (offset-1.25, offset+1.25), (.45, .90)],
                            options={"maxiter": 14, "ftol": 1e-7})
        if axis_score**2 >= -solution.fun*.98:
            line = axis_line.astype(np.float64)
        else:
            theta, position, width = solution.x
            d = (np.cos(theta)*self.x+np.sin(theta)*self.y-position)/width
            line = np.exp(-.5*d*d)
        amplitude = (weight*image) @ line / (weight*line @ line + .12)
        return line if abs(amplitude) >= .039 else None

    def fit(self, image, footprint, prev, detect, early):
        weight = 1/(1+(footprint/(.075 if early else .23))**2)
        weight = np.ascontiguousarray(np.maximum(weight, .07))
        lines = [] if detect else prev
        model = self.background(image, weight, lines)
        if detect:
            for _ in range(3):
                covered = np.maximum.reduce(lines) if lines else 0.
                resid = np.clip(image-model, -.20, .20)
                line = self.ridge(resid, np.ascontiguousarray(weight*(1-covered**2)))
                if line is None:
                    break
                lines.append(line)
                model = self.background(image, weight, lines)
        residual = image-model
        weight *= np.minimum(1, .048/np.maximum(abs(residual), 1e-12))
        return self.background(image, weight, lines), lines


class Acquisition:
    def __init__(self, scan, uv, axial, radial):
        self.image = np.ascontiguousarray(scan["image"].reshape(len(uv), -1))
        self.f, self.n = uv.shape[:2]
        self.k = len(scan["knots"])
        self.h = scan["image"].shape[-1]
        self.branch = scan["branch"]
        self.b = int(self.branch[-1])+1
        self.groups = np.split(np.arange(self.n), np.flatnonzero(np.diff(self.branch))+1)
        self.np = self.n*self.k
        self.geom = self.np+self.b
        self.size = self.geom+4*self.f
        self.arrays = tuple(np.ascontiguousarray(a) for a in
                            (uv, axial, radial, scan["base"], scan["time"], scan["branch"]))

    def regularizer(self):
        """Difference operators on a branch, and weak detector calibration priors."""
        spatial, spatial2, mixed, temporal, temporal3, calibration = [], [], [], [], [], []
        for group in self.groups:
            p = (group[:, None]*self.k + np.arange(self.k))
            spatial.extend(zip(p[:-1].ravel(), p[1:].ravel()))
            spatial2.extend(zip(p[:-2].ravel(), p[1:-1].ravel(), p[2:].ravel()))
            mixed.extend(zip(p[:-1, :-1].ravel(), p[1:, :-1].ravel(),
                             p[:-1, 1:].ravel(), p[1:, 1:].ravel()))
            temporal.extend(zip(p[:, :-2].ravel(), p[:, 1:-1].ravel(), p[:, 2:].ravel()))
            temporal3.extend(zip(p[:, :-3].ravel(), p[:, 1:-2].ravel(),
                                 p[:, 2:-1].ravel(), p[:, 3:].ravel()))
        g = np.arange(self.geom, self.size).reshape(-1, 4)
        calibration.extend(zip(g[:-1].ravel(), g[1:].ravel()))

        def operator(indices, coefficients):
            if len(indices) == 0:
                return csr_matrix((0, self.size))
            indices = np.array(indices)
            count, order = indices.shape
            return csr_matrix((np.tile(coefficients, count),
                               (np.arange(count).repeat(order), indices.ravel())),
                              shape=(count, self.size))

        return (operator(spatial, [-1, 1]), operator(spatial2, [1, -2, 1]),
                operator(mixed, [1, -1, -1, 1]), operator(temporal, [1, -2, 1]),
                operator(temporal3, [-1, 3, -3, 1]), operator(calibration, [-1, 1]))

    def estimate(self):
        p = np.zeros((self.n, self.k))
        r = np.ones(self.b)
        d = np.zeros((self.f, 2))
        if not np.any(self.image):
            return p, r, d
        lib = kernels()
        handle = lib.study_new(self.f, self.n, self.k, self.h, self.b,
                               *map(address, self.arrays))
        try:
            with threadpool_limits(limits=1, user_api="blas"):
                result = self._optimize(lib, handle)
        finally:
            lib.study_free(handle)
        return (result[:self.np].reshape(self.n, self.k), result[self.np:self.geom],
                result[self.geom:].reshape(self.f, 4)[:, :2].copy())

    def _optimize(self, lib, handle):
        size = self.size
        x = np.r_[np.full(self.np, .045), np.ones(self.b),
                  np.tile([0., 0., .20, .20], self.f)]
        target = np.r_[np.zeros(self.np), x[self.np:]]
        lower = np.r_[np.zeros(self.np), np.full(self.b, .6),
                      np.tile([-2., -2., .02, .02], self.f)]
        upper = np.r_[np.full(self.np, .8), np.full(self.b, 1.4),
                      np.tile([2., 2., .46, .46], self.f)]
        artifact = AdditiveArtifacts(self.h)
        trial = np.empty_like(self.image)
        pred = np.empty_like(self.image)
        # Static support gives streak finding a view of the bare detector.
        support = x.copy()
        support[:self.np] = .17
        lib.study_render(handle, address(support), address(pred))
        support = pred.copy()
        lib.study_render(handle, address(x), address(pred))
        operators = self.regularizer()
        lines = [[] for _ in range(self.f)]
        additive = np.empty_like(self.image)
        groups = [np.r_[(group[:, None]*self.k+np.arange(self.k)).ravel(), self.np+b]
                  for b, group in enumerate(self.groups)]
        diagonal = np.empty(size)

        for iteration in range(12):
            early = iteration < 3
            detect = iteration in (0, 3, 7)
            for t in range(self.f):
                footprint = support[t] if early else pred[t]
                additive[t], lines[t] = artifact.fit(self.image[t]-pred[t], footprint,
                                                       lines[t], detect, early)
            residual = self.image-additive-pred
            threshold = .11 if iteration == 0 else (.075 if iteration < 3 else .050)
            weight = np.minimum(1., threshold/np.maximum(abs(residual), 1e-12))

            # Reweight curvature to retain sharp passage fronts and focal attenuation.
            temporal_curvature = abs(operators[3] @ x)
            spatial_curvature = abs(operators[1] @ x)
            diffusion = abs(operators[0] @ x)
            calibration_diff = abs(operators[-1] @ x)
            intensity_penalty = .025 + .10/(1+(x[:self.np]/.038)**2)
            ridge = np.r_[intensity_penalty, np.full(self.b, .008),
                          np.tile([.001, .001, .013, .018], self.f)]
            prior = diags(ridge).tocsr()
            strengths = (
                .48 + .48/(1+(diffusion/.018)**2),
                2.0 + 3.0/(1+(spatial_curvature/.018)**2),
                .36,
                .070 + .21/(1+(temporal_curvature/.038)**2),
                .019,
                np.tile([.005, .005, .065, .085], self.f-1)
                / np.sqrt(1+(calibration_diff/np.tile([.45, .45, .10, .10], self.f-1))**2),
            )
            for op, strength in zip(operators, strengths):
                prior += op.T @ op.multiply(np.broadcast_to(strength, (op.shape[0],))[:, None])
            damping = np.r_[np.full(self.np, .16 if iteration == 0 else .012),
                            np.full(self.b, .27 if iteration == 0 else .020),
                            np.tile([.06, .06, .085, .085], self.f)
                            * (2 if iteration == 0 else .35)]
            block_prior = prior + diags(damping)
            blocks = np.concatenate([block_prior[g][:, g].toarray().ravel() for g in groups])
            channel_diag = np.ascontiguousarray(block_prior.diagonal()[self.geom:])
            lib.study_setup(handle, address(x), address(weight), address(blocks),
                            address(channel_diag), address(diagonal))
            gradient = np.empty(size)
            lib.study_adjoint(handle, address(x), address(residual), address(gradient))
            gradient += ridge*target-prior @ x

            step = self._quadratic_step(lib, handle, x, gradient, block_prior,
                                        diagonal, lower, upper, 20 if early else 27)
            center = prior @ x - ridge*target
            old_value = self._loss(residual, threshold)
            for scale in (1., .5, .25, .125):
                candidate = np.clip(x+scale*step, lower, upper)
                lib.study_render(handle, address(candidate), address(trial))
                delta = candidate-x
                new_value = self._loss(self.image-additive-trial, threshold)
                new_value += center @ delta + .5*(delta @ (prior @ delta))
                if new_value < old_value:
                    change = np.max(abs(delta))
                    x = candidate
                    pred, trial = trial, pred
                    break
            else:
                change = 0.
            if iteration >= 8 and change < .002:
                break
        return x

    @staticmethod
    def _loss(residual, threshold):
        a = np.abs(residual)
        return np.sum(a*np.minimum(a, threshold) - .5*np.minimum(a, threshold)**2)

    @staticmethod
    def _quadratic_step(lib, handle, x, gradient, prior, diagonal, lower, upper, iterations):
        """Projected, preconditioned conjugate directions for the local quadratic."""
        lo, hi = lower-x, upper-x
        step = np.zeros_like(x)
        residual = gradient.copy()
        normal = np.empty_like(x)
        z = np.empty_like(x)
        last_direction = np.zeros_like(x)
        last_energy = 1.
        last_free = np.zeros_like(x, dtype=bool)
        for j in range(iterations):
            free = ~(((step <= lo+1e-10) & (residual < 0.))
                     | ((step >= hi-1e-10) & (residual > 0.)))
            projected = np.where(free, residual, 0.)
            if np.max(abs(projected)/np.sqrt(diagonal)) < .0014:
                break
            lib.study_precondition(handle, address(projected), address(z))
            z[~free] = 0.
            energy = projected @ z
            unchanged = np.array_equal(last_free, free)
            direction = z + (energy/last_energy if unchanged else 0.)*last_direction
            # A preconditioned direction can point outside the feasible box.
            direction[((step <= lo+1e-10) & (direction < 0.))
                      | ((step >= hi-1e-10) & (direction > 0.))] = 0.
            slope = direction @ residual
            if slope <= 0.:
                direction = projected/diagonal
                slope = direction @ residual
            lib.study_normal(handle, address(x), address(direction), address(normal))
            normal += prior @ direction
            curvature = direction @ normal
            alpha = slope/max(curvature, 1e-15)
            new_step = np.clip(step+alpha*direction, lo, hi)
            hit = np.any((step+alpha*direction < lo) | (step+alpha*direction > hi))
            if hit:
                delta = new_step-step
                lib.study_normal(handle, address(x), address(delta), address(normal))
                residual -= normal+prior @ delta
                last_free.fill(False)
            else:
                residual -= alpha*normal
                last_free = free
            step = new_step
            last_direction = direction
            last_energy = max(energy, 1e-15)
        return step
EOF
python3 - <<'PY'
from pathlib import Path
p=Path('gaussian_renderer/__init__.py')
s=p.read_text().replace('    raise NotImplementedError','    from .reconstruction import Acquisition\n\n    return Acquisition(scan, uv, axial, radial)')
p.write_text(s)
p=Path('scene/gaussian_model.py')
s=p.read_text().replace('    raise NotImplementedError','    offsets, widths, shifts = state.estimate()\n        self._time_opacity = offsets\n        return offsets, widths, shifts')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('gaussian_renderer/reconstruction.py')
s=p.read_text().replace('                change = 0.\n','                lib.study_render(handle, address(x), address(pred))\n                change = 0.\n')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('gaussian_renderer/reconstruction.py')
s=p.read_text().replace('.025 + .10/', '.006 + .045/').replace('.48 + .48/', '.28 + .30/').replace('                .36,','                .12,').replace('.070 + .21/', '.007 + .07/').replace('                .019,','                .0015,')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('gaussian_renderer/reconstruction.py')
s=p.read_text().replace('(.075 if early else .23)', '(.057 if early else .086)').replace('np.maximum(weight, .07)','np.maximum(weight, .012)').replace('footprint = support[t] if early else pred[t]', 'footprint = support[t] if early else np.maximum(.25*support[t], pred[t])').replace('.006 + .045/', '.003 + .032/').replace('.007 + .07/(1+(temporal_curvature/.038)**2)', '.002 + .042/(1+(temporal_curvature/.025)**2)').replace('                .0015,','                .0006,').replace('.28 + .30/', '.15 + .26/').replace('                .12,','                .07,')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('gaussian_renderer/reconstruction.cpp')
s=p.read_text().replace('vector<int> start, knot;', 'vector<int> start, priorOffset, knot;').replace('start(branches+1), knot(f)', 'start(branches+1), priorOffset(branches+1), knot(f)').replace('        for (int t=0; t<f; ++t) {\n            double s = time[t]*(k-1);','        for (int b=0; b<branches; ++b) {\n            int count=(start[b+1]-start[b])*k+1;\n            priorOffset[b+1]=priorOffset[b]+count*count;\n        }\n        for (int t=0; t<f; ++t) {\n            double s = time[t]*(k-1);').replace('prior+b*(last+1)*(last+1)', 'prior+priorOffset[b]')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('gaussian_renderer/reconstruction.py')
s=p.read_text().replace('        temporal_curvature =', '        temporal_curvature =')
s=s.replace('            temporal_curvature = abs(operators[3] @ x)','''            offsets = x[:self.np].reshape(self.n, self.k)
            nearby_peak = np.maximum.reduce((offsets[:, :-2], offsets[:, 1:-1], offsets[:, 2:])).ravel()
            quiet_curvature = .09/(1+(nearby_peak/.065)**4)
            temporal_curvature = abs(operators[3] @ x)''')
s=s.replace('.002 + .042/(1+(temporal_curvature/.025)**2)', '.002 + (.042+quiet_curvature)/(1+(temporal_curvature/.029)**2)')
s=s.replace('range(12):','range(11):').replace('20 if early else 27','18 if early else 23')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('gaussian_renderer/reconstruction.cpp')
s=p.read_text()
s=s.replace('''                    for (int row=p.y0; row<p.y1; ++row)
                        for (int col=p.x0; col<p.x1; ++col, ++entry) {
                            double u=q[row*h+col];
                            s+=u*p.opacity[entry];
                            r+=u*p.width[entry];
                        }''','''                    int cols=p.x1-p.x0;
                    for (int row=p.y0; row<p.y1; ++row, entry+=cols) {
                        const double* values=q+row*h+p.x0;
                        #pragma omp simd reduction(+:s,r)
                        for (int col=0; col<cols; ++col) {
                            double u=values[col];
                            s+=u*p.opacity[entry+col];
                            r+=u*p.width[entry+col];
                        }
                    }''')
s=s.replace('''                double rr=0.;
                for (int i=0; i<count; ++i) {''','''                double rr=0.;
                vector<double> ar(count, 0.);
                for (int i=0; i<count; ++i) {''')
s=s.replace('''                    double ar=0.;
                    int ii=i*k+lo;
                    for (int j=0; j<count; ++j) {''','''                    int ii=i*k+lo;
                    for (int j=0; j<=i; ++j) {''')
s=s.replace('''                        double pp=0., pr=0., wr=0.;''','''                        double pp=0., pr=0., rp=0., wr=0.;''')
s=s.replace('''                            for (int col=x0; col<x1; ++col, ++pi, ++qi, ++w) {
                                double a0=p.opacity[pi]*(*w);
                                pp+=a0*q.opacity[qi];
                                pr+=a0*q.width[qi];
                                wr+=p.width[pi]*(*w)*q.width[qi];
                            }''','''                            #pragma omp simd reduction(+:pp,pr,rp,wr)
                            for (int col=0; col<x1-x0; ++col) {
                                double a0=p.opacity[pi+col]*w[col];
                                double w0=p.width[pi+col]*w[col];
                                pp+=a0*q.opacity[qi+col];
                                pr+=a0*q.width[qi+col];
                                rp+=w0*q.opacity[qi+col];
                                wr+=w0*q.width[qi+col];
                            }''')
s=s.replace('''                        ar+=pr;
                        rr+=wr;
                    }
                    M(last,ii)+=fac*u*ar;
                    M(ii,last)+=fac*u*ar;
                    M(last,ii+1)+=fac*v*ar;
                    M(ii+1,last)+=fac*v*ar;''','''                        ar[i]+=pr;
                        rr+=wr;
                        if (i!=j) {
                            M(jj,ii)+=s*u*u;
                            M(jj,ii+1)+=s*v*u;
                            M(jj+1,ii)+=s*u*v;
                            M(jj+1,ii+1)+=s*v*v;
                            ar[j]+=rp;
                            rr+=wr;
                        }
                    }
                }
                for (int i=0; i<count; ++i) {
                    int ii=i*k+lo;
                    M(last,ii)+=fac*u*ar[i];
                    M(ii,last)+=fac*u*ar[i];
                    M(last,ii+1)+=fac*v*ar[i];
                    M(ii+1,last)+=fac*v*ar[i];''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('gaussian_renderer/reconstruction.py')
s=p.read_text().replace('''        diagonal = np.empty(size)

        for iteration''','''        diagonal = np.empty(size)
        frames = self.image.reshape(self.f, self.h, self.h)
        footprint = support.reshape(frames.shape)
        bare = np.maximum(footprint[:, :, 1:], footprint[:, :, :-1]) < .035
        differences = abs(np.diff(frames, axis=2))
        noise = np.array([
            np.median(delta[mask] if mask.sum() > 150 else delta)/.95387255
            for delta, mask in zip(differences, bare)
        ])
        noise = np.clip(noise, .018, .026)
        precision = (.022/noise[:, None])**2

        for iteration''')
s=s.replace('''            threshold = .11 if iteration == 0 else (.075 if iteration < 3 else .050)
            weight = np.minimum(1., threshold/np.maximum(abs(residual), 1e-12))''','''            threshold = (.11 if iteration == 0 else (.075 if iteration < 3 else 2.3*noise[:, None]))
            weight = precision*np.minimum(1., threshold/np.maximum(abs(residual), 1e-12))''')
s=s.replace('self._loss(residual, threshold)', 'self._loss(residual, threshold, precision)').replace('self._loss(self.image-additive-trial, threshold)', 'self._loss(self.image-additive-trial, threshold, precision)').replace('def _loss(residual, threshold):', 'def _loss(residual, threshold, precision):').replace('return np.sum(a*np.minimum(a, threshold) - .5*np.minimum(a, threshold)**2)', 'capped = np.minimum(a, threshold)\n        return np.sum(precision*capped*(a-.5*capped))')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('gaussian_renderer/reconstruction.py')
s=p.read_text().replace('check=True, stdout=subprocess.DEVNULL,','check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,')
s=s.replace('        def profile(params, gradient=False):','        def profile(params):').replace('            if not gradient:\n                return line\n','').replace('solution = minimize(profile, [angle, offset, .68], args=(True,), jac=True,', 'solution = minimize(profile, [angle, offset, .68], jac=True,')
s=s.replace('spatial, spatial2, mixed, temporal, temporal3, calibration = [], [], [], [], [], []','spatial, spatial2, mixed, temporal, temporal3 = [], [], [], [], []').replace('        calibration.extend(zip(g[:-1].ravel(), g[1:].ravel()))','        calibration = list(zip(g[:-1].ravel(), g[1:].ravel()))')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('gaussian_renderer/reconstruction.py')
s=p.read_text().replace('range(11):','range(10):').replace('18 if early else 23','16 if early else 20')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('gaussian_renderer/reconstruction.py')
s=p.read_text().replace('self.basis = np.column_stack(basis)','self.basis = np.ascontiguousarray(np.column_stack(basis), dtype=np.float32)')
start=s.index('    def background(')
end=s.index('    def ridge(', start)
s=s[:start]+'''    def field_system(self, image, weight):
        weighted = self.basis.T * weight.astype(np.float32)
        normal = (weighted @ self.basis).astype(np.float64)
        normal.flat[::len(normal)+1] += self.penalty
        rhs = weighted @ image.astype(np.float32)
        return weighted, normal, rhs

    def background(self, image, weight, lines, system):
        weighted, normal, rhs = system
        if not lines:
            coeff = solve(normal, rhs, assume_a="pos", check_finite=False)
            return self.basis @ coeff
        line_basis = np.column_stack(lines).astype(np.float32)
        cross = weighted @ line_basis
        weighted_lines = line_basis.T * weight.astype(np.float32)
        line_normal = weighted_lines @ line_basis
        line_normal.flat[::len(lines)+1] += .15
        extended = np.block([[normal, cross], [cross.T, line_normal]])
        rhs = np.r_[rhs, weighted_lines @ image.astype(np.float32)]
        coeff = solve(extended, rhs, assume_a="pos", check_finite=False)
        return self.basis @ coeff[:len(normal)] + line_basis @ coeff[len(normal):]

'''+s[end:]
start=s.index('    def fit(self, image, footprint')
end=s.index('\n\nclass Acquisition:', start)
s=s[:start]+'''    def fit(self, image, footprint, prev, previous_field, detect, early):
        weight = 1/(1+(footprint/(.057 if early else .086))**2)
        weight = np.ascontiguousarray(np.maximum(weight, .012))
        lines = [] if detect else prev
        model = previous_field
        if detect:
            system = self.field_system(image, weight)
            model = self.background(image, weight, lines, system)
            for _ in range(3):
                covered = np.maximum.reduce(lines) if lines else 0.
                resid = np.clip(image-model, -.20, .20)
                line = self.ridge(resid, np.ascontiguousarray(weight*(1-covered**2)))
                if line is None:
                    break
                lines.append(line)
                model = self.background(image, weight, lines, system)
        residual = image-model
        weight *= np.minimum(1, .048/np.maximum(abs(residual), 1e-12))
        return self.background(image, weight, lines, self.field_system(image, weight)), lines
'''+s[end:]
s=s.replace('lines[t], detect, early)', 'lines[t], additive[t], detect, early)')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('gaussian_renderer/reconstruction.py')
s=p.read_text().replace('range(10):','range(11):').replace('16 if early else 20','17 if early else 22').replace('additive = np.empty_like(self.image)','additive = np.zeros_like(self.image)')
s=s.replace('np.median(delta[mask] if mask.sum() > 150 else delta)/.95387255','np.median(delta[mask] if mask.sum() > 150 else delta)/.95387255')
s=s.replace('        differences = abs(np.diff(frames, axis=2))','        # The median absolute difference of independent standard Gaussians is 0.95387255.\n        differences = abs(np.diff(frames, axis=2))')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('gaussian_renderer/reconstruction.cpp')
s=p.read_text().replace('''            for (int i=0; i<n; ++i) {
                Patch& p=patches[t*n+i];''','''            // The derivatives of log survival above become intensity derivatives
            // after multiplication by the product of survival factors.
            for (int i=0; i<n; ++i) {
                Patch& p=patches[t*n+i];''',1)
s=s.replace('''    void adjoint(const double* x, const double* residual, double* out) {
        for''','''    void adjoint(const double* x, const double* residual, double* out) {
        // Backpropagate the residual through detector persistence in reverse time.
        for''')
s=s.replace('''    void precompute(const double* x, const double* prior, const double* penalty) {
        #pragma''','''    void precompute(const double* x, const double* prior, const double* penalty) {
        // The local blocks are only a preconditioner. The normal operator retains
        // cross-branch overlap and the full detector response.
        #pragma''')
p.write_text(s)
PY
