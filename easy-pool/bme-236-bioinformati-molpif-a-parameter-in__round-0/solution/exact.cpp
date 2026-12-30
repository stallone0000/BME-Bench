#include <vector>
#include <algorithm>
using namespace std;

// Sums over partial bijections. Rows are atoms, bits name observed slots.
extern "C" double reduce(int n, const double *w, const int *adj,
                          double *mass, double *bond, double *suffix) {
    int end = (1<<n)-1;
    vector<double> f(end+1);
    suffix[end]=1;
    for(int mask=end-1; mask>=0; --mask) {
        int a=__builtin_popcount(mask);
        double s=0;
        for(int bits=end^mask; bits; bits&=bits-1) {
            int i=__builtin_ctz(bits);
            s+=w[a*n+i]*suffix[mask|(1<<i)];
        }
        suffix[mask]=s;
    }
    f[0]=1;
    for(int mask=0;mask<end;mask++) {
        int a=__builtin_popcount(mask);
        for(int bits=end^mask; bits; bits&=bits-1) {
            int i=__builtin_ctz(bits), to=mask|(1<<i);
            double t=f[mask]*w[a*n+i];
            f[to]+=t;
            mass[i*n+a]+=t*suffix[to];
        }
    }
    for(int a=0;a<n;a++) for(int b=0;b<a;b++) if(adj[a*n+b]) {
        // Complete all atoms except the two endpoints first.
        int order[20], k=0;
        for(int l=0;l<n;l++) if(l!=a && l!=b) order[k++]=l;
        fill(f.begin()+1,f.end(),0.);
        for(int mask=0;mask<end;mask++) {
            int depth=__builtin_popcount(mask);
            if(depth<n-2) {
                auto row=w+order[depth]*n;
                for(int bits=end^mask; bits; bits&=bits-1) {
                    int i=__builtin_ctz(bits);
                    f[mask|(1<<i)]+=f[mask]*row[i];
                }
            } else if(depth==n-2) {
                int i=__builtin_ctz(end^mask),j=__builtin_ctz((end^mask)^(1<<i));
                double p=f[mask]*(w[a*n+i]*w[b*n+j]+w[a*n+j]*w[b*n+i]);
                bond[i*n+j]+=p;
                bond[j*n+i]+=p;
            }
        }
    }
    return suffix[0];
}
