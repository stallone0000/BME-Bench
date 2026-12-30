#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;

// Suffix partition on a used set and its last atom. Retain conditional
// transition probabilities for the forward bond pass and ancestral draws.
extern "C" double reduce(int n, double *u, double *link, int *g,
                         double *mass, double *bond, double *tr) {
    int full=(1<<n)-1;
    vector<double> z((full+1)*n, -INFINITY);
    fill_n(&z[full*n],n,0.);
    for(int m=full-1;m>=0;m--){
        int i=__builtin_popcount(m);
        for(int tail=m?m:1;tail;tail&=tail-1){
            int a=__builtin_ctz(tail), r=m*n+a;
            double *t=tr+r*n, top=-INFINITY;
            for(int bset=full^m;bset;bset&=bset-1){
                int b=__builtin_ctz(bset);
                t[b]=u[i*n+b]+z[(m|(1<<b))*n+b]+(i?link[((i-1)*n+a)*n+b]:0.);
                top=max(top,t[b]);
            }
            if(!isfinite(top))continue;
            double s=0;
            for(int bset=full^m;bset;bset&=bset-1){
                int b=__builtin_ctz(bset);
                s+=t[b]=exp(t[b]-top);
            }
            for(int b=0;b<n;b++)t[b]/=s;
            z[r]=top+log(s);
        }
    }
    if(!isfinite(z[0]))return z[0];
    // Each cell carries the joint mass of the prefix and each earlier
    // slot's atom identity. Contract with adjacency when extending it.
    vector<double> p(z.size());
    static vector<double> past;
    past.assign(z.size()*n*n,0.);
    p[0]=1;
    for(int m=0;m<full;m++){
        int i=__builtin_popcount(m);
        for(int tail=m?m:1;tail;tail&=tail-1){
            int a=__builtin_ctz(tail), r=m*n+a;
            if(!p[r])continue;
            auto src=past.data()+r*n*n;
            for(int bset=full^m;bset;bset&=bset-1){
                int b=__builtin_ctz(bset), q=(m|(1<<b))*n+b;
                double w=tr[r*n+b];
                if(!w)continue;
                double y=p[r]*w;
                p[q]+=y;
                mass[i*n+b]+=y;
                auto dst=past.data()+q*n*n;
                dst[i*n+b]+=y;
                for(int j=0;j<i*n;j++)dst[j]+=src[j]*w;
                for(int k=m;k;k&=k-1){
                    int c=__builtin_ctz(k);
                    if(g[b*n+c])for(int j=0;j<i;j++)bond[i*n+j]+=src[j*n+c]*w;
                }
            }
        }
    }
    for(int i=0;i<n;i++)for(int j=0;j<i;j++)bond[j*n+i]=bond[i*n+j];
    return z[0];
}
