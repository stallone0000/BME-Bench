// GPL-3. Use pooled slopes with profiled condition variances to search supports.
// Iterate the condition weights when refitting the selected model.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;

namespace {
constexpr int maxTerms=7, maxGroups=5;
struct Fit {
    int parent[maxTerms]{}, size=0;
    double beta[maxTerms]{}, cost=1e100;
    void add(int i) {parent[size++]=i;}
};

struct Trial {
    int d,h,groups;
    double *gram,*df,*gain;
    int width;
    double penalty;
    // Predictors enter the structural equation multiplied by target gain.
    double moment(int i,int j,int y,const double *w) const {
        int pos=i*width+j;
        double v=0;
        for(int k=0;k<groups;k++){
            double g=gain[k*d+y];
            v+=gram[pos+k*width*width]*w[k]*(i==y?1:g)*(j==y?1:g);
        }
        return v;
    }

    Fit fit(int y, Fit forced, const vector<int>& extras,int steps) const {
        double w[maxGroups];
        fill_n(w,groups,1.);
        Fit best;
        for(int it=0;it<steps;it++){
            Fit f=forced;
            double L[maxTerms][maxTerms]{}, rhs[maxTerms]{};
            double rss=moment(y,y,y,w);
            int nz=0, delayed=0;
            for(int m=0;m<maxTerms;m++){
                // Triangular projection of each optional column onto the current model.
                double win=-1e100, coeff=0, drop=0;
                int pick=-1;
                bool fixed=m<forced.size;
                for(int a=0;a<(fixed?1:(int)extras.size());a++){
                    int q=fixed?forced.parent[m]:extras[a];
                    if(!fixed && (q>=h?delayed==1:nz==2)) continue;
                    if(find(f.parent,f.parent+m,q)!=f.parent+m) continue;
                    double v=moment(q,q,y,w), c=moment(q,y,y,w), z[maxTerms];
                    for(int b=0;b<m;b++){
                        double t=moment(q,f.parent[b],y,w);
                        for(int u=0;u<b;u++) t-=z[u]*L[b][u];
                        z[b]=t/L[b][b];
                        v-=z[b]*z[b];
                        c-=z[b]*rhs[b];
                    }
                    if(v<=1e-12) continue;
                    double delta=c*c/v;
                    double score=delta/rss;
                    if(score>win){
                        pick=q; win=score; drop=delta;
                        copy_n(z,m,L[m]);
                        L[m][m]=sqrt(v);
                        coeff=c/L[m][m];
                    }
                }
                if(pick<0) break;
                if(!fixed){
                    double n=0;
                    for(int k=0;k<groups;k++) n+=df[k];
                    if(win*n < penalty+(pick>=h?0.:1.5)) break;
                    f.add(pick);
                    if(pick>=h) delayed++; else nz++;
                }
                rhs[m]=coeff;
                rss-=drop;
                if(m+1>=forced.size && (extras.empty() || (delayed && nz==2))) break;
            }
            for(int a=f.size-1;a>=0;a--){
                double t=rhs[a];
                for(int b=a+1;b<f.size;b++) t-=L[b][a]*f.beta[b];
                f.beta[a]=t/L[a][a];
            }
            double loss=penalty*(f.size-1)+1.5*nz;
            for(int k=0;k<groups;k++){
                auto G=gram+k*width*width;
                double g=gain[k*d+y], r=G[y*width+y];
                for(int a=0;a<f.size;a++){
                    auto row=G+f.parent[a]*width;
                    double c=-2*row[y];
                    for(int b=0;b<f.size;b++) c+=g*row[f.parent[b]]*f.beta[b];
                    r+=g*f.beta[a]*c;
                }
                w[k]=df[k]/max(1e-12,r);
                loss-=df[k]*log(w[k]);
            }
            f.cost=loss;
            if(f.cost<best.cost) best=f;
        }
        return best;
    }
};
}

extern "C" void network(int *dims,double *gram,double *df,double *gain,int *seed,
                        int *permit,int *order,double *out,double *lag) {
    int d=dims[0], h=dims[1], groups=dims[2], final=dims[3];
    double n=0;
    for(int g=0;g<groups;g++) n+=df[g];
    Trial trial{d,h,groups,gram,df,gain,h+d,log(n)+.8};
    int N=1<<d;
    vector<double> table(d*N,1e100);
    for(int j=0;j<d;j++){
        vector<int> extras;
        for(int i=0;i<d;i++) if(i!=j) extras.push_back(h+i);
        for(int i=d;i<h;i++) if(final || seed[j*h+i]) extras.push_back(i);
        auto value=&table[j*N];
        Fit chosen;
        int possible=0;
        for(int i=0;i<d;i++) if(i!=j && (!final || permit[i+d*j])) possible|=1<<i;
        for(int mask=possible;;mask=(mask-1)&possible){
            if(__builtin_popcount(mask)<=3){
                Fit x;
                x.add(h+j);
                for(int bits=mask;bits;bits&=bits-1) x.add(__builtin_ctz(bits));
                auto f=trial.fit(j,x,extras,1);
                value[mask]=f.cost;
                if(f.cost<chosen.cost) chosen=f;
            }
            if(!mask) break;
        }
        if(final){
            chosen=trial.fit(j,chosen,{},10);
            for(int a=0;a<chosen.size;a++){
                int q=chosen.parent[a];
                double v=clamp(chosen.beta[a],-3.,3.);
                if(q<d) out[q+d*j]=v;
                if(q>=h) lag[q-h+d*j]=v;
            }
        } else {
            // For each possible prefix, minimize over available instant parents.
            for(int b=1;b<N;b*=2)
              for(int m=0;m<N;m+=2*b)
                for(int r=m;r<m+b;r++) value[r+b]=min(value[r+b],value[r]);
        }
    }
    if(final) return;
    vector<double> dp(N,1e100);
    vector<int> sink(N);
    dp[0]=0;
    for(int m=1;m<N;m++) for(int b=m;b;b&=b-1){
        int j=__builtin_ctz(b), rest=m^(1<<j);
        double cost=dp[rest]+table[j*N+rest];
        if(cost<dp[m]) {dp[m]=cost; sink[m]=j;}
    }
    int m=N-1;
    for(int r=d-1;r>=0;r--){
        int j=sink[m]; order[r]=j+1; m^=1<<j;
    }
}
