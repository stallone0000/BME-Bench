#include "kernel.hpp"
#include <numeric>
namespace panel {
namespace {
using Cube=std::vector<Matrix>;

// Sum out the untransmitted allele conditional on what each parent passed on.
Matrix posterior(Cube& v,const double *freq,int H) {
    Row ma(H),pa(H);
    for(int a=0;a<H;a++) for(int b=0;b<H;b++) {
        ma[a]+=v[0][a][b]*freq[b];
        pa[a]+=v[1][a][b]*freq[b];
    }
    Matrix answer(4,Row(H));
    for(int a=0;a<H;a++) for(int b=0;b<H;b++) {
        double p=v[2][a][b]*ma[a]*pa[b]*freq[a]*freq[b];
        answer[0][a]+=p;
        answer[2][b]+=p;
    }
    for(int s:{0,2}) {
        double sum=std::accumulate(answer[s].begin(),answer[s].end(),0.);
        for(int a=0;a<H;a++) {
            answer[s][a]/=sum;
            for(int b=0;b<H;b++)
                answer[s+1][b]+=answer[s][a]*v[s/2][a][b]*freq[b]/(s?pa[a]:ma[a]);
        }
    }
    return answer;
}
}

Calls resolve(const Family& f) {
    int n=f.member.size(),L=f.loci,H=f.h,K=L*H;
    int left[]={0,2,0},right[]={1,3,2};
    Calls out{Matrix(n,Row(K)),Matrix(4,f.frequency)};
    // Relaxed trio genotype updates. Integrate over all transmitted and
    // untransmitted pairs locally with the other loci's expected read density.
    Matrix p(3,f.frequency);
    for(int iter=0;iter<18;iter++) {
        for(int rep=0;rep<L;rep++) {
            int l=iter%2 ? L-1-rep : rep;
            int k=l*H;
            Cube v(3,Matrix(H,Row(H,1)));
            for(int i=0;i<n;i++) {
                int s=f.member[i];
                auto& r=f.evidence[i];
                double noise=1e-10;
                for(int j=0;j<K;j++) if(j/H!=l) noise+=p[s][j]*r[j];
                auto& m=v[s];
                double best=0;
                for(int a=0;a<H;a++) for(int b=0;b<H;b++) {
                    m[a][b]*=noise+.5*(r[k+a]+r[k+b]);
                    best=std::max(best,m[a][b]);
                }
                for(auto& row:m) for(double& x:row) x=std::max(x/best,1e-90);
            }
            auto post=posterior(v,f.frequency.data()+k,H);
            for(int j=0;j<H;j++) {
                for(int c=0;c<4;c++) out.copies[c][k+j]=std::min(1.,post[c][j]);
                for(int s=0;s<3;s++) {
                    double u=.5*(post[left[s]][j]+post[right[s]][j]);
                    p[s][k+j]=.75*u+.25*p[s][k+j];
                }
            }
        }
    }
    for(int i=0;i<n;i++) {
        auto& r=out.origin[i];
        double z=0;
        for(int j=0;j<K;j++)
            z+=(r[j]=f.evidence[i][j]*(.998*p[f.member[i]][j]+.002*f.frequency[j]));
        for(auto& x:r) x=x/z*.99999+.00001/K;
    }
    return out;
}
}
