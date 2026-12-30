#include "kernel.hpp"
#include <numeric>
#include <array>
#include <map>

namespace panel {
namespace {
using Code=std::array<int,4>;
struct States {
    int L,H,K,S=1,G=1;
    std::vector<Code> path;
    std::vector<std::array<int,8>> genome;
    std::vector<int> index;
    Row prior;

    explicit States(const Family& f): L(f.loci),H(f.h),K(L*H) {
        int pairs[6][6],U=0;
        std::vector<std::pair<int,int>> ab;
        for(int a=0;a<H;a++) for(int b=0;b<=a;b++) {
            pairs[a][b]=pairs[b][a]=U++;
            ab.emplace_back(a,b);
        }
        for(int l=0;l<L;l++) { S*=H; G*=U; }
        for(int i=0;i<S;i++) {
            Code x{};
            double pr=1;
            for(int l=0,u=i;l<L;l++,u/=H) {
                x[l]=l*H+u%H;
                pr*=f.frequency[x[l]];
            }
            prior.push_back(pr);
            path.push_back(x);
        }
        for(int i=0;i<G;i++) {
            std::array<int,8> z{};
            for(int l=0,u=i;l<L;l++,u/=U) {
                z[2*l]=l*H+ab[u%U].first;
                z[2*l+1]=l*H+ab[u%U].second;
            }
            genome.push_back(z);
        }
        for(auto& x:path) for(auto& y:path) {
            int id=0;
            for(int l=L-1;l>=0;l--)
                id=id*U+pairs[x[l]%H][y[l]%H];
            index.push_back(id);
        }
    }

    // All fragments are independent conditional on the unordered genotypes.
    // Use one scale per sample, shared by all candidate genomes.
    Row likelihood(const Family& f,int who) const {
        Row weight(G,1);
        int count=0;
        for(size_t i=0;i<f.member.size();i++) if(f.member[i]==who) {
            const auto& v=f.evidence[i];
            for(int g=0;g<G;g++) {
                auto& z=genome[g];
                double x=v[z[0]]+v[z[1]]+v[z[2]]+v[z[3]];
                if(L>2) x+=v[z[4]]+v[z[5]];
                if(L>3) x+=v[z[6]]+v[z[7]];
                weight[g]*=x+1e-12;
            }
            if(++count%12==0) {
                double scale=*std::max_element(weight.begin(),weight.end());
                for(auto& x:weight) x/=scale;
            }
        }
        return weight;
    }

    // For each ordered collection of transmitted alleles, sum over
    // untransmitted copies. Contract both parents through the child.
    Calls infer(const Family& f) const {
        Calls out{Matrix(f.member.size(),Row(K)),Matrix(4,Row(K))};
        Row likes[3],post[3];
        for(int s=0;s<3;s++) {
            likes[s]=likelihood(f,s);
            post[s].resize(G);
        }
        Matrix parental(2,Row(S)),back(2,Row(S));
        for(int s=0;s<2;s++) for(int a=0;a<S;a++) {
            double x=0;
            for(int b=0;b<S;b++) x+=prior[b]*likes[s][index[a*S+b]];
            parental[s][a]=x*prior[a];
        }
        double sum=0;
        for(int a=0;a<S;a++) for(int b=0;b<S;b++) {
            int g=index[a*S+b];
            double child=likes[2][g];
            back[0][a]+=child*parental[1][b];
            back[1][b]+=child*parental[0][a];
            double joint=parental[0][a]*parental[1][b]*child;
            post[2][g]+=joint;
            sum+=joint;
        }
        for(int s=0;s<2;s++) for(int a=0;a<S;a++) for(int b=0;b<S;b++) {
            int g=index[a*S+b];
            double joint=prior[a]*prior[b]*back[s][a]*likes[s][g];
            post[s][g]+=joint;
            for(int l=0;l<L;l++) {
                out.copies[2*s][path[a][l]]+=joint/sum;
                out.copies[2*s+1][path[b][l]]+=joint/sum;
            }
        }
        for(auto& r:out.copies) for(double& x:r) x=std::min(1.,x);
        // Integrate paired origin probabilities over each member's genomes.
        for(int s=0;s<3;s++) {
            for(int g=0;g<G;g++) {
                double w=post[s][g]/sum;
                if(w<1e-12) continue;
                auto& z=genome[g];
                for(size_t i=0;i<f.member.size();i++) if(f.member[i]==s) {
                    auto& v=f.evidence[i];
                    double total=0;
                    for(int k=0;k<2*L;k++) total+=v[z[k]];
                    for(int k=0;k<2*L;k++) out.origin[i][z[k]]+=w*v[z[k]]/total;
                }
            }
        }
        for(auto& r:out.origin) {
            double mass=std::accumulate(r.begin(),r.end(),0.);
            for(auto& x:r) x=.99999*x/mass+.00001/K;
        }
        return out;
    }
};
}

Calls resolve(const Family& f) { return States(f).infer(f); }
}
