#include <algorithm>
#include <cmath>
#include <vector>
#include <array>
using namespace std;

// At the boundary before i the lowest bit is the origin at i-1.
// Append the new allele in bit zero. The full seven-bit word is
// only needed while evaluating fragments that end at this locus.
constexpr int D=64;
using Msg=array<double,D>;
using Kernel=array<double,2*D>;

// Log zero represents excluded paths, including exact phase constraints.
constexpr double impossible = -INFINITY;

double logadd(double a, double b) {
    if (a == impossible) return b;
    if (b == impossible) return a;
    return max(a,b) + log1p(exp(-abs(a-b)));
}

extern "C" int infer(int n, int count, const int* pairs, const double* table,
                      int nf, const double* reads, int nh, const int* phase,
                      double* out) {
    vector<Kernel> weight(n);
    for(auto& w:weight) w.fill(0);
    for(int k=0;k<nf;++k){
        double junk=*reads++;
        int m=int(*reads++);
        int end=int(reads[3*(m-1)]);
        double flip[7], keep[7];
        for(int j=0;j<m;++j){
            double e=reads[3*j+2];
            flip[j]=e ? log(e) : impossible;
            keep[j]=log1p(-e);
        }
        double clean=log1p(-junk)-log(2.);
        double noise=junk ? log(junk)-m*log(2.) : impossible;
        // Complementing every origin simply exchanges the two templates.
        for(int x=0;x<D;++x){
            double a=0,b=0;
            for(int j=0;j<m;++j){
                int delta=end-int(reads[3*j]);
                int match=((x>>delta)&1)^int(reads[3*j+1]);
                a+=match ? keep[j] : flip[j];
                b+=match ? flip[j] : keep[j];
            }
            double ll=logadd(clean+logadd(a,b),noise);
            weight[end][x]+=ll;
            weight[end][2*D-1-x]+=ll;
        }
        reads+=3*m;
    }
    for(int k=0;k<nh;k++,phase+=3){
        int i=phase[0],d=i-phase[1];
        for(int x=0;x<2*D;++x)
            if(((x^(x>>d))&1)!=phase[2]) weight[i][x]=impossible;
    }
    vector<vector<int>> ends(n);
    vector<int> last(n,-1);
    for(int k=0;k<count;k++){
        int i=pairs[2*k],j=pairs[2*k+1];
        ends[j].push_back(k);
        last[i]=max(last[i],j);
    }
    vector<vector<double>> sums(4,vector<double>(n+2*count));
    double logmass[4]={};
    for(int h=0;h<4;h++){
        auto& res=sums[h];
        const double *t=table+4*n*h;
        vector<Msg> transition(n);
        Msg back{};  // Terminal log likelihood is zero for every suffix.
        for(int i=n-1;i>=0;--i){
            Msg prev;
            double scale=impossible;
            for(int s=0;s<D;s++){
                int x=2*s;
                double a=weight[i][x]+t[4*i]+back[x%D];
                double b=weight[i][x+1]+t[4*i+2]+back[x%D+1];
                prev[s]=logadd(a,b);
                scale=max(scale,prev[s]);
                // Unreachable boundaries carry no forward probability.
                transition[i][s]=isfinite(b) ? exp(b-prev[s]) : 0.;
            }
            if(!isfinite(scale)){
                logmass[h]=impossible;
                break;
            }
            for(int s=0;s<D;s++) back[s]=prev[s]-scale;
            logmass[h]+=scale;
        }
        if(!isfinite(logmass[h]) || !isfinite(back[0])){
            logmass[h]=impossible;
            continue;
        }
        logmass[h]+=back[0];
        // Smoothed transition probabilities permit propagation of all
        // previously requested endpoint indicators without rescaling.
        vector<Msg> joint(n);
        Msg prob{};
        prob[0]=1;
        for(int i=0;i<n;i++){
            const Msg& one=transition[i];
            auto advance=[&](Msg& v){
                Msg w;
                for(int s=0;s<D/2;s++){
                    double b=v[s]*one[s]+v[s+D/2]*one[s+D/2];
                    w[2*s]=v[s]+v[s+D/2]-b;
                    w[2*s+1]=b;
                }
                v=w;
            };
            advance(prob);
            for(int s=1;s<D;s+=2) res[i]+=prob[s];
            for(int j=0;j<i;j++) if(last[j]>=i) advance(joint[j]);
            for(int k:ends[i]){
                int j=pairs[2*k];
                double p10=0;
                for(int s=0;s<D;s+=2) p10+=joint[j][s];
                double p01=res[i]-res[j]+p10;
                res[n+2*k]=p10+p01;
                res[n+2*k+1]=p10*t[4*j+3]*t[4*i+1]+p01*t[4*j+1]*t[4*i+3];
            }
            if(last[i]>i)
                for(int s=1;s<D;s+=2) joint[i][s]=prob[s];
        }
    }
    double best=*max_element(logmass,logmass+4), total=0;
    if(!isfinite(best)) return 0;
    for(int h=0;h<4;h++){
        if(!isfinite(logmass[h])) continue;
        double w=exp(logmass[h]-best);
        total+=w;
        for(int j=0;j<n+2*count;j++) out[j]+=w*sums[h][j];
    }
    for(int j=0;j<n+2*count;j++) out[j]/=total;
    return 1;
}
