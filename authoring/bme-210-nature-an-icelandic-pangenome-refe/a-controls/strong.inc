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

    // For each ordered pair (old, fresh), record the likelihood ending
    // on each physical template. A clean wash emits only from fresh.
    struct Pair { double old=0, fresh=0; };
    struct Pulse {
        const Partition& p;
        const Family& f;
        int K;
        double c;
        std::vector<Pair> tail,adj;
        Pulse(const Partition& p,const Family& f,bool first):
            p(p),f(f),K(f.h*f.loci),c(first?0:p.collision),tail(K*K),adj(K*K) {
            for(int a=0;a<K;a++) for(int b=0;b<K;b++)
                tail[a*K+b]=trace(a,b,{});
        }
        Pair trace(int a,int b,Pair back,Matrix* origin=nullptr) const {
            auto v=[&](int i,int j){return f.evidence[p.begin+i][j]+1e-6;};
            double x[16],y[16],pure=1;
            x[0]=v(0,a); y[0]=0;
            for(int i=1;i<p.count;i++){
                double t=p.switch_prob[i-1];
                x[i]=v(i,a)*((1-t)*x[i-1]+t*y[i-1]);
                y[i]=v(i,b)*((1-t)*y[i-1]+t*x[i-1]);
            }
            for(int i=0;i<p.count;i++) pure*=v(i,b);
            int n=p.count-1;
            if(origin){
                double single=(1-c)*pure*back.fresh;
                for(int i=n;i>=0;i--){
                    auto& r=(*origin)[p.begin+i];
                    r[a]+=c*x[i]*back.old;
                    r[b]+=c*y[i]*back.fresh+single;
                    if(i){
                        double t=p.switch_prob[i-1],u=v(i,a)*back.old,w=v(i,b)*back.fresh;
                        back={(1-t)*u+t*w,(1-t)*w+t*u};
                    }
                }
            }
            return {c*x[n],c*y[n]+(1-c)*pure};
        }
        void emit(Matrix& origin) const {
            for(int j=0;j<K*K;j++) if(adj[j].old || adj[j].fresh)
                trace(j/K,j%K,adj[j],&origin);
        }
    };

    using Genome=std::array<int,8>;
    struct Train {
        int D,K;
        std::vector<Pulse> pulses;
        std::array<std::vector<int>,9> layer;
        using Cell=std::array<double,8>;
        std::vector<Cell> alpha,beta;
        Train(int d,int k):D(d),K(k),alpha(1<<d),beta(1<<d){
            for(int m=0;m<(1<<D);m++) layer[__builtin_popcount(m)].push_back(m);
        }
        // State after each pulse is the set of spent physical copies
        // and the latest fresh copy (one pulse memory). Even an unseen draw is spent.
        double run(const Genome& z,double posterior=0) {
            int n=pulses.size(),all=(1<<D)-1;
            double loglike=0,scale[8];
            alpha[0][0]=1;
            for(int t=0;t<n;t++){
                auto& p=pulses[t];
                for(int m:layer[t+1]) alpha[m]={};
                for(int m:layer[t]){
                    double total=0;
                    for(int b=all^m;b;b&=b-1) total+=p.p.capture[z[__builtin_ctz(b)]];
                    for(int b=all^m;b;b&=b-1){
                        int j=__builtin_ctz(b),col=z[j];
                        double w=p.p.capture[col]/total;
                        auto& dest=alpha[m|(1<<j)];
                        for(int a=m?m:1;a;a&=a-1){
                            int i=__builtin_ctz(a);
                            auto q=p.tail[z[i]*K+col];
                            double fwd=alpha[m][i]*w;
                            dest[j]+=fwd*q.old;
                            dest[j]+=fwd*q.fresh;
                        }
                    }
                }
                double total=0;
                for(int m:layer[t+1]) for(int i=0;i<D;i++) total+=alpha[m][i];
                scale[t]=total;
                double inv=1/total;
                for(int m:layer[t+1]) for(int i=0;i<D;i++) alpha[m][i]*=inv;
                loglike+=std::log(total);
            }
            if(!posterior) return loglike;
            for(int m:layer[n]) beta[m].fill(1.);
            // Backward messages have their own normalization. Contract
            // pulse adjoints across genomes before smoothing the reads.
            for(int t=n-1;t>=0;t--){
                auto& p=pulses[t];
                double norm=0;
                for(int m:layer[t+1]) for(int i=0;i<D;i++) norm+=alpha[m][i]*beta[m][i];
                double peak=0, factor=posterior/(norm*scale[t]);
                for(int m:layer[t]){
                    double total=0;
                    for(int b=all^m;b;b&=b-1) total+=p.p.capture[z[__builtin_ctz(b)]];
                    beta[m]={};
                    for(int b=all^m;b;b&=b-1){
                        int j=__builtin_ctz(b),col=z[j];
                        auto& tail=beta[m|(1<<j)];
                        double w=p.p.capture[col]/total;
                        for(int a=m?m:1;a;a&=a-1){
                            int i=__builtin_ctz(a),k=z[i]*K+col;
                            auto q=p.tail[k];
                            beta[m][i]+=w*(q.old*tail[j]+q.fresh*tail[j]);
                            double u=alpha[m][i]*w;
                            p.adj[k].old+=factor*u*tail[j];
                            p.adj[k].fresh+=factor*u*tail[j];
                        }
                    }
                    for(int i=0;i<D;i++) peak=std::max(peak,beta[m][i]);
                }
                for(int m:layer[t]) for(int i=0;i<D;i++) beta[m][i]/=peak;
            }
            return loglike;
        }
    };

    using Batch=std::vector<Train>;
    Row likelihood(Batch& batch) const {
        Row weight(G);
        for(auto& train:batch) for(int g=0;g<G;g++)
            weight[g]+=train.run(genome[g]);
        double best=*std::max_element(weight.begin(),weight.end());
        for(double& w:weight) w=std::exp(std::max(-190.,w-best));
        return weight;
    }

    // For each ordered collection of transmitted alleles, sum over
    // untransmitted copies. Contract both parents through the child.
    Calls infer(const Family& f) const {
        Calls out{Matrix(f.member.size(),Row(K)),Matrix(4,Row(K))};
        Batch batch[3];
        for(auto& p:f.partitions) {
            auto& b=batch[f.member[p.begin]];
            if(b.empty() || b.back().pulses.size()==2*L) b.emplace_back(2*L,K);
            auto& list=b.back().pulses;
            list.emplace_back(p,f,list.empty());
        }
        Row likes[3],post[3];
        for(int s=0;s<3;s++) {
            likes[s]=likelihood(batch[s]);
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
        for(int s=0;s<3;s++) for(auto& train:batch[s]){
            for(int g=0;g<G;g++) if(post[s][g]>sum*1e-14)
                train.run(genome[g],post[s][g]/sum);
            for(auto& pulse:train.pulses) pulse.emit(out.origin);
        }
        for(auto& r:out.origin) {
            double mass=std::accumulate(r.begin(),r.end(),0.);
            for(auto& x:r) x=std::min(1.,x/mass);
        }
        return out;
    }
};
}

Calls resolve(const Family& f) { return States(f).infer(f); }
}
