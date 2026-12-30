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

    // Well-mixed barcode doublet. Integrate independent
    // template selections. The order of the two labels is exchangeable.
    struct Bundle {
        const Partition& p;
        int D;
        double v[16][18], joint[18][18], mass[18][18]{};
        explicit Bundle(const Partition& part,const Family& f):p(part),D(2*f.loci) {
            int k=f.h*f.loci;
            for(int i=0;i<p.count;i++) for(int a=0;a<k;a++)
                v[i][a]=f.evidence[p.begin+i][a]+1e-7;
            for(int a=0;a<k;a++) for(int b=0;b<=a;b++) {
                double x=.5*v[0][a],y=.5*v[0][b];
                for(int i=1;i<p.count;i++) {
                    double t=(p.switch_prob[i-1]==0 ? 0. : .5),u=(1-t)*x+t*y;
                    y=((1-t)*y+t*x)*v[i][b];
                    x=u*v[i][a];
                }
                joint[a][b]=joint[b][a]=x+y;
            }
        }

        // Include both the singleton and doublet terms, with replacement.
        // The normalizer depends on all copies, including homozygous ones.
        double evaluate(const std::array<int,8>& z,double posterior=0) {
            double total=0,single=0,pair=0;
            for(int i=0;i<D;i++) {
                int a=z[i];
                double x=p.capture[a];
                total+=x;
                single+=x*joint[a][a];
                double sum=x*joint[a][a];
                for(int j=0;j<i;j++) sum+=2*p.capture[z[j]]*joint[a][z[j]];
                pair+=x*sum;
            }
            double s=(1-p.collision)/total,d=p.collision/(total*total);
            double like=s*single+d*pair;
            if(posterior>0) {
                double scale=posterior/like;
                for(int i=0;i<D;i++) {
                    int a=z[i];
                    double x=p.capture[a]*scale;
                    mass[a][a]+=x*s;
                    for(int j=0;j<D;j++) mass[a][z[j]]+=x*d*p.capture[z[j]];
                }
            }
            return like;
        }

        // Sum smoothed source probabilities after marginalizing the trio.
        void emit(Matrix& origin,int k) {
            for(int a=0;a<k;a++) for(int b=0;b<=a;b++) {
                double w=mass[a][b]+(a==b?0:mass[b][a]);
                if(!w) continue;
                double x[16],y[16];
                x[0]=.5*v[0][a]; y[0]=.5*v[0][b];
                for(int i=1;i<p.count;i++) {
                    double t=(p.switch_prob[i-1]==0 ? 0. : .5);
                    x[i]=((1-t)*x[i-1]+t*y[i-1])*v[i][a];
                    y[i]=((1-t)*y[i-1]+t*x[i-1])*v[i][b];
                }
                double u=1,r=1;
                for(int i=p.count-1;i>=0;i--) {
                    origin[p.begin+i][a]+=w*x[i]*u;
                    origin[p.begin+i][b]+=w*y[i]*r;
                    if(i) {
                        double t=(p.switch_prob[i-1]==0 ? 0. : .5),l=u*v[i][a],h=r*v[i][b];
                        u=(1-t)*l+t*h;
                        r=(1-t)*h+t*l;
                    }
                }
            }
        }
    };

    Row likelihood(const Family& f,int who) const {
        Row weight(G);
        for(auto& p:f.partitions) if(f.member[p.begin]==who) {
            Bundle b(p,f);
            for(int g=0;g<G;g++) weight[g]+=std::log(b.evaluate(genome[g]));
        }
        double best=*std::max_element(weight.begin(),weight.end());
        for(double& w:weight) w=std::exp(std::max(-190.,w-best));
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
        for(auto& p:f.partitions) {
            Bundle b(p,f);
            int who=f.member[p.begin];
            for(int g=0;g<G;g++) {
                double w=post[who][g]/sum;
                if(w>1e-13) b.evaluate(genome[g],w);
            }
            b.emit(out.origin,K);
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
