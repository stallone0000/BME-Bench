#include "kernel.hpp"
namespace panel {
Calls resolve(const Family& f) {
    Calls out{f.evidence,Matrix(4,f.frequency)};
    Matrix observed(3,f.frequency);
    for(size_t i=0;i<f.member.size();i++) {
        auto& r=out.origin[i];
        double total=0;
        for(size_t j=0;j<r.size();j++) total+=(r[j]*=f.frequency[j]);
        for(size_t j=0;j<r.size();j++) {
            r[j]/=total;
            observed[f.member[i]][j]+=r[j];
        }
    }
    for(int s=0;s<2;s++) for(int l=0;l<f.loci;l++) {
        double t=0,u=0;
        for(int j=l*f.h;j<(l+1)*f.h;j++) {
            u+=(out.copies[s*2+1][j]=observed[s][j]);
            t+=(out.copies[s*2][j]=observed[s][j]*observed[2][j]/f.frequency[j]);
        }
        for(int j=l*f.h;j<(l+1)*f.h;j++) {
            out.copies[s*2][j]/=t;
            out.copies[s*2+1][j]/=u;
        }
    }
    return out;
}
}
