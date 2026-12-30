#include "flux.hpp"
using namespace phys;

static State shift(const State &z, const State &r, double h){
    State y;
    for(int i=0;i<13;i++) y[i]=z[i]+h*r[i];
    return y;
}
static void advance(State &z, const Flux &f, double cs, double sn){
    auto a=f.rate(z,cs,sn);
    auto b=f.rate(shift(z,a,.5),cs,sn);
    auto c=f.rate(shift(z,b,.5),cs,sn);
    auto d=f.rate(shift(z,c,1.),cs,sn);
    for(int i=0;i<13;i++)
        z[i]=std::max(0.,z[i]+(a[i]+2*b[i]+2*c[i]+d[i])/6);
}
extern "C" void evolve(const double *p, const double *init, int offset, int n, int m,
                       const double *input, double *out){
    Flux f(p);
    for(int j=0;j<m;j++){
        State z=initial;
        if(init) std::copy(init,init+13,z.begin());
        for(int i=0;i<n;i++){
            double th=(offset+i)*(2*M_PI/288);
            z[10]+=*input++*6000/BW;
            z[0]+=*input++*1000;
            for(int k=0;k<5;k++) advance(z,f,std::cos(th),std::sin(th));
            std::copy(z.begin(),z.end(),out);
            out+=13;
        }
    }
}
