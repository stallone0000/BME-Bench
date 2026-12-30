#include <array>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <cstdio>
using namespace std;
using Bits=uint64_t;
constexpr int N=48,K=8;
struct History {
    unsigned char m,c,s,l[N];
};
using Point=array<int,3>;
vector<Point> points;
vector<History> candidates;
int n,k,par[N],fixed_at[N],delta[N][K],x[N];
Bits route[N];
int count_bits(Bits b){return __builtin_popcountll(b);}

bool dominates(Point a,Point b){
    return a!=b && a[0]<=b[0] && a[1]<=b[1] && a[2]<=b[2];
}

// Deferred cost already includes the conditional minimum for each
// unvisited branch. Only deviations from that envelope need charging.
void branch(int i,int m,Bits edges,int sources,Bits earlier,int reached){
    int c=count_bits(edges)+count_bits(earlier);
    Point optimistic={m,c+k-count_bits(reached),max(count_bits(sources),1)};
    for(Point f:points)if(dominates(f,optimistic))return;
    if(i==n){
        if(find(points.begin(),points.end(),optimistic)==points.end()){
            points.erase(remove_if(points.begin(),points.end(),
                [&](Point f){return dominates(optimistic,f);}),points.end());
            points.push_back(optimistic);
        }
        History h={(unsigned char)m,(unsigned char)c,(unsigned char)count_bits(sources),{}};
        copy(x,x+n,h.l);
        candidates.push_back(h);
        return;
    }
    int a=i?x[par[i]]:0;
    for(int j=0;j<(i?k:1);j++){
        int b=(a+j)%k;
        x[i]=b;
        int next=m+delta[i][b]+(a!=b)-min(delta[i][a],1);
        Bits e=edges,r=earlier;
        int s=sources;
        route[i]=(a==b)?0:(Bits(1)<<(a*k+b));
        Bits added=route[i];
        if(added)s|=1<<a;
        int w=fixed_at[i]&~(1<<b);
        if(w){
            s|=1<<b;
            added|=Bits(w)<<(b*k);
        }
        if(added & edges)
            for(int u=par[i];u>0;u=par[u])if(route[u]&added)r|=Bits(1)<<u;
        branch(i+1,next,e|added,s,r,reached|fixed_at[i]|(1<<b));
    }
}
int main(){
    while(scanf("%d%d",&n,&k)==2){
        points.clear();candidates.clear();
        int base=0;
        for(int i=0;i<n;i++){
            if(scanf("%d%d",par+i,fixed_at+i)!=2)return 1;
            for(int a=0;a<k;a++)delta[i][a]=count_bits(fixed_at[i]&~(1<<a));
        }
        for(int i=n-1;i>=0;i--){
            int val=*min_element(delta[i],delta[i]+k);
            base+=val;
            for(int a=0;a<k;a++){
                delta[i][a]-=val;
                if(i)delta[par[i]][a]+=min(1,delta[i][a]);
            }
        }
        branch(0,base+min(1,delta[0][0]),0,0,0,1);
        int size=candidates.size();
        fwrite(&size,4,1,stdout);
        for(auto &h:candidates)fwrite(&h,1,3+n,stdout);
    }
}
