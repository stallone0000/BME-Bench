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
    // Truncate only the two coarse optimization passes.
    double support = delta > .052 ? 13. : 25.;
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
