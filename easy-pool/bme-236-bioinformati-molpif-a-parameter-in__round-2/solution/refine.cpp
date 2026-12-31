#include <algorithm>
using namespace std;

// Refine the dictionary selection on the full support by feasible
// transpositions and path changes. Hold the other seven draws fixed.
extern "C" void polish(int n,int H,double bw,double *gram,double *linear,
    double *cost,double *bond,int *k,int *g,int *h,int *l,unsigned char *ok){
    const int w=n*H;
    for(int pass=0;pass<7;pass++){
        bool improved=false;
        for(int s=0;s<8;s++){
            int *p=l+s*n;
            int cnt[14][13]={};
            double unary[14][70],pair[14][14];
            for(int i=0;i<n;i++){
                for(int j=0;j<i;j++)pair[i][j]=-8*bond[i*n+j];
                for(int d=0;d<w;d++)unary[i][d]=linear[i*w+d];
                for(int r=0;r<8;r++)if(r!=s){
                    int a=l[r*n+i];
                    cnt[i][k[a]]++;
                    for(int j=0;j<i;j++)pair[i][j]+=g[a*n+l[r*n+j]];
                    for(int d=0;d<w;d++)unary[i][d]+=2*gram[(h[r]*n+a)*w+d];
                }
                for(int d=0;d<w;d++){
                    int t=k[d%n],m=cnt[i][t];
                    double *c=cost+9*(13*i+t);
                    unary[i][d]+=c[m+1]-c[m];
                }
            }
            auto score=[&](int id){
                for(int i=1;i<n;i++)
                    if(!ok[((id*(n-1)+i-1)*n+p[i-1])*n+p[i]])return 1e100;
                double sum=0;
                for(int i=0;i<n;i++){
                    sum+=unary[i][id*n+p[i]];
                    for(int j=0;j<i;j++)if(g[p[i]*n+p[j]])sum+=4*bw*pair[i][j];
                }
                return sum;
            };
            double best=score(h[s]);
            int u=0,v=0,pose=h[s];
            for(int z=0;z<H;z++){
                for(int i=0;i<n;i++)for(int j=0;j<=i;j++){
                    if(i==j && i)continue;
                    swap(p[i],p[j]);
                    double q=score(z);
                    if(q+1e-9<best){u=i;v=j;pose=z;best=q;}
                    swap(p[i],p[j]);
                }
            }
            improved|=u!=v||pose!=h[s];
            swap(p[u],p[v]);
            h[s]=pose;
        }
        if(!improved)break;
    }
}
