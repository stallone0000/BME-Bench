#include "kernel.hpp"
#include <numeric>
namespace panel {
namespace {
constexpr int M=12;
struct Table {
    double x[M][M]{};
    void normalize(int h) {
        double sum=0;
        for(int a=0;a<h;a++) for(int b=0;b<h;b++) sum+=x[a][b];
        for(int a=0;a<h;a++) for(int b=0;b<h;b++) x[a][b]/=sum;
    }
};
// Collapse the two untransmitted haplotypes before joining the parents.
// Return the pair marginals needed by each sequenced individual.
void pedigree(Table* t,const double* prior,int h,Matrix& copies,int offset) {
    double parental[2][M]{},child[2][M]{};
    for(int s=0;s<2;s++)
        for(int a=0;a<h;a++) for(int b=0;b<h;b++)
            parental[s][a]+=t[s].x[a][b]*prior[a]*prior[b];
    for(int a=0;a<h;a++) for(int b=0;b<h;b++) {
        child[0][a]+=t[2].x[a][b]*parental[1][b];
        child[1][b]+=t[2].x[a][b]*parental[0][a];
        t[2].x[a][b]*=parental[0][a]*parental[1][b];
    }
    t[2].normalize(h);
    for(int s=0;s<2;s++) {
        for(int a=0;a<h;a++) for(int b=0;b<h;b++)
            t[s].x[a][b]*=prior[a]*prior[b]*child[s][a];
        t[s].normalize(h);
        for(int a=0;a<h;a++) for(int b=0;b<h;b++) {
            copies[2*s][offset+a]+=t[s].x[a][b];
            copies[2*s+1][offset+b]+=t[s].x[a][b];
        }
    }
}
}

Calls resolve(const Family& f) {
    const int n=f.member.size(),L=f.loci,H=f.h,K=L*H;
    Calls out{Matrix(n,Row(K)),Matrix(4,Row(K))};
    Matrix previous(n,Row(L)),next=previous;
    for(int i=0;i<n;i++) for(int j=0;j<K;j++)
        previous[i][j/H]+=f.evidence[i][j]*f.frequency[j];
    Row other(n);
    for(int step=0;step<20;step++) {
        for(auto& r:out.copies) std::fill(r.begin(),r.end(),0.);
        for(int l=0;l<L;l++) {
            int o=l*H;
            Table t[3];
            for(auto& tab:t) for(int a=0;a<H;a++) for(int b=0;b<H;b++) tab.x[a][b]=1;
            for(int i=0;i<n;i++) {
                double x=1e-10;
                for(int k=0;k<L;k++) if(k!=l) x+=previous[i][k];
                other[i]=x;
                auto& tab=t[f.member[i]];
                auto p=f.evidence[i].data()+o;
                double scale=x+*std::max_element(p,p+H);
                for(int a=0;a<H;a++) for(int b=0;b<H;b++)
                    tab.x[a][b]*=(x+.5*(p[a]+p[b]))/scale;
                if(i%16==15) for(auto& u:t) u.normalize(H);
            }
            for(auto& u:t) u.normalize(H);
            pedigree(t,f.frequency.data()+o,H,out.copies,o);
            for(int i=0;i<n;i++) {
                auto& tab=t[f.member[i]];
                auto p=f.evidence[i].data()+o;
                double u[M]{},sum=0;
                // Remove this fragment's own factor before predicting its
                // origin, including the uncertainty about its source copy.
                for(int a=0;a<H;a++) for(int b=0;b<H;b++) {
                    double w=tab.x[a][b]/(2*other[i]+p[a]+p[b]);
                    u[a]+=w;
                    u[b]+=w;
                    sum+=2*w;
                }
                double evidence=0;
                for(int a=0;a<H;a++)
                    evidence+=(out.origin[i][o+a]=p[a]*u[a]/sum);
                next[i][l]=.38*previous[i][l]+.62*evidence;
            }
        }
        previous.swap(next);
    }
    for(auto& r:out.origin) {
        double s=std::accumulate(r.begin(),r.end(),0.);
        for(double& x:r) x=x/s*.99999+.00001/K;
    }
    for(auto& r:out.copies) for(double& x:r) x=std::min(1.,x);
    return out;
}
}
