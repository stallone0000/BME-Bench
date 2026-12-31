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
    vector<int> start, priorOffset, knot;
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
          start(branches+1), priorOffset(branches+1), knot(f), frac(f), clean(f*m), shifted(f*m), signal(f*m),
          pred(f*m), dx(f*m), dy(f*m), da(f*m), db(f*m), weight(f*m), left(f*m), right(f*m),
          patches(f*n), blocks(branches+f), factors(branches+f),
          blockInput(branches), blockOutput(branches), diagonal(size) {
        for (int i=0; i<n; ++i) ++start[branch[i]+1];
        for (int b=0; b<branches; ++b) start[b+1] += start[b];
        for (int b=0; b<branches; ++b) {
            int count=(start[b+1]-start[b])*k+1;
            priorOffset[b+1]=priorOffset[b]+count*count;
        }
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
            // The derivatives of log survival above become intensity derivatives
            // after multiplication by the product of survival factors.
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
        // Backpropagate the residual through detector persistence in reverse time.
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
                    int cols=p.x1-p.x0;
                    for (int row=p.y0; row<p.y1; ++row, entry+=cols) {
                        const double* values=q+row*h+p.x0;
                        #pragma omp simd reduction(+:s,r)
                        for (int col=0; col<cols; ++col) {
                            double u=values[col];
                            s+=u*p.opacity[entry+col];
                            r+=u*p.width[entry+col];
                        }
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
        // The local blocks are only a preconditioner. The normal operator retains
        // cross-branch overlap and the full detector response.
        #pragma omp parallel for num_threads(2) schedule(static)
        for (int b=0; b<branches; ++b) {
            int first=start[b], count=start[b+1]-first, last=count*k;
            MatrixXd& M=blocks[b];
            M=Eigen::Map<const MatrixXd>(prior+priorOffset[b],last+1,last+1);
            for (int t=0; t<f; ++t) {
                double a=x[geom+4*t+2], stay=1-x[geom+4*t+3];
                double fac=stay*stay*(1-.65*a)/(1-.5*std::pow(1-stay,2));
                int lo=knot[t];
                double v=frac[t], u=1-v;
                double rr=0.;
                vector<double> ar(count, 0.);
                for (int i=0; i<count; ++i) {
                    const Patch& p=patches[t*n+first+i];
                    int ii=i*k+lo;
                    for (int j=0; j<=i; ++j) {
                        const Patch& q=patches[t*n+first+j];
                        int x0=std::max(p.x0,q.x0), x1=std::min(p.x1,q.x1);
                        if (x1<=x0) continue;
                        double pp=0., pr=0., rp=0., wr=0.;
                        int pw=p.x1-p.x0, qw=q.x1-q.x0;
                        for (int y=std::max(p.y0,q.y0); y<std::min(p.y1,q.y1); ++y) {
                            int pi=(y-p.y0)*pw+x0-p.x0;
                            int qi=(y-q.y0)*qw+x0-q.x0;
                            const double* w=weight.data()+t*m+y*h+x0;
                            #pragma omp simd reduction(+:pp,pr,rp,wr)
                            for (int col=0; col<x1-x0; ++col) {
                                double a0=p.opacity[pi+col]*w[col];
                                double w0=p.width[pi+col]*w[col];
                                pp+=a0*q.opacity[qi+col];
                                pr+=a0*q.width[qi+col];
                                rp+=w0*q.opacity[qi+col];
                                wr+=w0*q.width[qi+col];
                            }
                        }
                        int jj=j*k+lo;
                        double s=fac*pp;
                        M(ii,jj)+=s*u*u;
                        M(ii+1,jj)+=s*v*u;
                        M(ii,jj+1)+=s*u*v;
                        M(ii+1,jj+1)+=s*v*v;
                        ar[i]+=pr;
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
                    M(ii+1,last)+=fac*v*ar[i];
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
