#include "runSim.hpp"
extern "C" int run(const double *q,const double *init,int n,double *states,double *obs) {
    Params p;
    static_assert(sizeof(p)==NP*sizeof(double));
    std::memcpy(&p,q,sizeof p);
    double h=60./p.HR/96, f[15];
    for(int i=0;i<n;i++){
        if(!advance((i+1)*h,h,p,i?states+15*(i-1):init,states+15*i)) return i;
        model((i+1)*h,states+15*i,p,f,obs+16*i);
    }
    return n;
}
extern "C" uint64_t calls() {return evaluations;}
