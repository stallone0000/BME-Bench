#include <bits/stdc++.h>
using namespace std;
struct Interval{int chr,hap,lo,hi;};
struct Chrom{int id,len,a,b;double flip;};
struct Site{int interval,after;double weight;};
struct Window{int chr,lo,hi;double total,contrast,st,sc;};
struct Node{int path_ID=-1;};
struct Component{int id;vector<int> nodes;bool is_circle;int n_centromere;};
struct Genome{
    vector<Interval> intervals;
    vector<Chrom> chromosomes;
    vector<Node> bp;
    vector<Site> sites;
    vector<Window> windows;
    vector<Component> paths;
    void load(){
        int c,n,j,k,w;
        cin>>c>>n>>j>>k>>w;
        vector<int> L(23);
        for(int i=0;i<c;i++){
            Chrom x;
            cin>>x.id>>x.len>>x.a>>x.b>>x.flip;
            L[x.id]=x.len;
            chromosomes.push_back(x);
        }
        bp.resize(2*n);
        vector<int> link(n*2,-1);
        vector<bool> terminal(n*2);
        for(int i=0;i<n;i++){
            Interval v;
            cin>>v.chr>>v.hap>>v.lo>>v.hi;
            intervals.push_back(v);
            terminal[2*i]=v.lo==1;
            terminal[2*i+1]=v.hi==L[v.chr];
        }
        for(int a,b;j--;){cin>>a>>b;link[a]=b;link[b]=a;}
        sites.resize(k);
        for(auto &s:sites) cin>>s.interval>>s.after>>s.weight;
        windows.resize(w);
        for(auto &v:windows) cin>>v.chr>>v.lo>>v.hi>>v.total>>v.contrast>>v.st>>v.sc;
        vector<int> cls(2*n);
        for(int i=0;i<2*n;i++) cls[i]=terminal[i]?0:link[i]==-1?1:2;
        for(int t=0;t<3;t++) for(int i=0;i<2*n;i++){
            if(cls[i]!=t||bp[i].path_ID!=-1) continue;
            Component v{int(paths.size()),{},t==2,0};
            for(int p=i;p>=0 && bp[p].path_ID<0;p=link[p^1]){
                bp[p].path_ID=bp[p^1].path_ID=v.id;
                v.nodes.insert(v.nodes.end(),{p,p^1});
                for(auto &s:sites) if(s.interval==p/2) v.n_centromere=1;
            }
            paths.push_back(v);
        }
    }
};
using Probabilities=vector<vector<double>>;
Probabilities infer(const Genome&);
int main(){
    int count;
    cin>>count;
    while(count--){
        Genome g;
        g.load();
        for(auto &v:infer(g)){
            for(double x:v) cout<<setprecision(16)<<x<<" ";
            cout<<"\n";
        }
    }
}
