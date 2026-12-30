#include <algorithm>
#include <vector>
#include <cstdio>
#include <random>
using namespace std;
using Mask=unsigned long long;
int pop(Mask a){return __builtin_popcountll(a);}
int n,k,p[48],w[48],dp[48][8];
struct State{
    Mask edges,repeats;
    int sources,seen,bound;
    unsigned char y[48];
    double score;
};
int main(){
    mt19937 gen(400);
    while(scanf("%d%d",&n,&k)==2){
        for(int i=0;i<n;i++)if(scanf("%d%d",p+i,w+i)!=2)return 1;
        for(int i=n-1;i>=0;i--){
            int best=999;
            for(int v=0;v<k;v++){
                int t=pop(w[i]&~(1<<v));
                for(int j=i+1;j<n;j++)if(p[j]==i)t+=dp[j][v];
                best=min(best,dp[i][v]=t);
            }
            for(int v=0;v<k;v++)dp[i][v]=min(dp[i][v],best+1);
        }
        vector<State> beam(1);
        beam.front().bound=dp[0][0];
        for(int i=0;i<n;i++){
            vector<State> next;
            next.reserve(beam.size()*k);
            for(auto &old:beam){
                int a=i?old.y[p[i]]:0;
                for(int b=0;b<(i?k:1);b++){
                    State v=old;
                    v.y[i]=b;
                    v.bound+=pop(w[i]&~(1<<b))+(a!=b)-dp[i][a];
                    for(int j=i+1;j<n;j++)if(p[j]==i)v.bound+=dp[j][b];
                    Mask e=Mask(w[i]&~(1<<b))<<(b*k);
                    if(e)v.sources|=1<<b;
                    if(a!=b){e|=1ULL<<(a*k+b);v.sources|=1<<a;}
                    if(e&v.edges)for(int j=p[i];j>0;j=p[j])
                        if((e>>(v.y[p[j]]*k+v.y[j]))&1)v.repeats|=1ULL<<j;
                    v.edges|=e;
                    v.seen|=w[i]|(1<<b);
                    int c=pop(v.edges)+pop(v.repeats)+k-pop(v.seen);
                    double s=max(1,pop(v.sources));
                    // Random tie breaking avoids prefix ordering bias.
                    v.score=v.bound+.65*c+.55*s+.25*(gen()/4294967296.);
                    next.push_back(v);
                }
            }
            if(next.size()>8192){
                nth_element(next.begin(),next.begin()+8192,next.end(),[](auto &l,auto &r){return l.score<r.score;});
                next.resize(8192);
            }
            beam.swap(next);
        }
        int size=beam.size();
        fwrite(&size,4,1,stdout);
        for(auto &h:beam){
            unsigned char t[3]={(unsigned char)h.bound,(unsigned char)(pop(h.edges)+pop(h.repeats)),(unsigned char)pop(h.sources)};
            fwrite(t,1,3,stdout);fwrite(h.y,1,n,stdout);
        }
    }
}
