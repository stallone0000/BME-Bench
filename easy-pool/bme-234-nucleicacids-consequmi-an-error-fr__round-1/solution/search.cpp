#include <stdexcept>
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>
using namespace std;

// Each layer is a perfect matching between first and last reads.
// Replacing an alternating cycle keeps both marginals exactly fixed.
struct Search {
    int n,r;
    const int *edges;
    const double *g;
    int *out;
    mt19937 rng{19537};
    vector<int> adj[64];
    int pick[3][64], owner[256], inverse[3][64];
    double grad[3][256], value, best=1e100;
    int head(int i) const {return edges[2*i];}
    int tail(int i) const {return edges[2*i+1];}
    bool seen[64];

    bool augment(int a,int u){
        for(int e:adj[u]){
            int v=tail(e);
            if(owner[e]!=3 || seen[v])continue;
            seen[v]=true;
            int old=inverse[a][v];
            if(old<0 || augment(a,old)){
                pick[a][u]=e;
                inverse[a][v]=u;
                return true;
            }
        }
        return false;
    }

    void init(){
        fill(owner,owner+n,3);
        value=0;
        for(int a=0;a<3;a++){
            fill(inverse[a],inverse[a]+r,-1);
            for(int u=0;u<r;u++)shuffle(adj[u].begin(),adj[u].end(),rng);
            for(int u=0;u<r;u++){
                fill(seen,seen+r,false);
                if(!augment(a,u))throw logic_error("missing matching");
            }
            fill(grad[a],grad[a]+n,0.);
            for(int t=0;t<=a;t++)for(int u=0;u<r;u++){
                int e=pick[t][u];
                owner[e]=t;
                for(int i=0;i<n;i++)grad[a][i]+=g[n*e+i];
            }
            for(int t=0;t<=a;t++)for(int u=0;u<r;u++)value+=grad[a][pick[t][u]]/(a+1);
        }
    }

    // Switch layers a and b on a cycle. Layer 3 holds unused edges.
    // Only prefix sums for a <= t < b change.
    int src[65], dst[65];
    double delta(int a,int b,int l,int m){
        double norm=0;
        for(int i=l;i<m;i++){
            int x=src[i],y=dst[i];
            const double *gx=g+x*n,*gy=g+y*n;
            norm+=gx[x]+gy[y]-2*gx[y];
            for(int j=l;j<i;j++)norm+=2*((gx[src[j]]-gx[dst[j]])+(gy[dst[j]]-gy[src[j]]));
        }
        double d=0;
        for(int t=a;t<b;t++){
            double dot=0;
            for(int i=l;i<m;i++)dot+=grad[t][dst[i]]-grad[t][src[i]];
            d+=(norm+2*dot)/(t+1);
        }
        return d;
    }
    void accept(int a,int b,int l,int m,double d){
        value+=d;
        for(int i=l;i<m;i++){
            int x=src[i],y=dst[i],u=head(x);
            owner[x]=b;owner[y]=a;
            pick[a][u]=y;inverse[a][tail(y)]=u;
            if(b<3){pick[b][u]=x;inverse[b][tail(x)]=u;}
            for(int t=a;t<b;t++)
                for(int j=0;j<n;j++)grad[t][j]+=g[n*y+j]-g[n*x+j];
        }
        if(value<best){
            best=value;
            for(int t=0;t<3;t++)copy_n(pick[t],r,out+t*r);
        }
    }
    void walk(int steps,double start,int cap){
        double temp=start,rate=exp(log(.012/start)/steps);
        for(int it=0;it<steps;it++,temp*=rate){
            int a=rng()%3,b=3;
            if((rng()&7)==0){
                b=(a+1)%3;
                if(a>b)swap(a,b);
            }
            int u=rng()%r,l=0,m=0;
            int pos[64];fill(pos,pos+r,-1);
            while(pos[u]<0 && m<cap){
                pos[u]=m;
                src[m]=pick[a][u];
                int e;
                if(b==3){
                    do e=adj[u][rng()%adj[u].size()];while(owner[e]!=3);
                }else e=pick[b][u];
                dst[m++]=e;
                u=inverse[a][tail(e)];
            }
            l=pos[u];
            if(l<0)continue;
            double d=delta(a,b,l,m);
            if(d<0 || (d<22*temp && rng()<exp(-d/temp)*4294967296.))
                accept(a,b,l,m,d);
        }
    }
    void run(int starts,int steps){
        for(int i=0;i<n;i++)adj[head(i)].push_back(i);
        for(int j=0;j<starts;j++){
            init();
            accept(0,1,0,0,0);
            walk(steps,1.2,r);
        }
    }
};
extern "C" void design(int n,int r,const int* edges,const double*g,int*out,int starts,int steps){
    Search s{n,r,edges,g,out};
    s.run(starts,steps);
}
