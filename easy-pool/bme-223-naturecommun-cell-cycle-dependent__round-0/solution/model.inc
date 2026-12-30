#include "path.hpp"
using Vec=vector<double>;
using Table=vector<Vec>;
struct Model{
    int n;
    Table local;
    vector<map<int,Table>> pairwise;
    void interact(int i,int j,int x,int y,double e){
        if(e==0) return;
        auto &m=pairwise[i][j];
        if(m.empty()) m.assign(local[i].size(),Vec(local[j].size()));
        m[x][y]+=e;
    }

    struct Piece { int col,lo,hi,sign,hap; };
    Model(const Genome &g){
        int m=g.paths.size();
        n=m+g.chromosomes.size();
        local.resize(n);
        pairwise.resize(n);
        int phase[23]={};
        for(auto c:g.chromosomes){
            phase[c.id]=m;
            local[m++]={log1p(-c.flip),log(c.flip)};
        }
        // Project each possible inheritance onto the two homologs.
        vector<pair<int,int>> states;
        vector<Piece> pieces[23];
        for(const auto &p:g.paths){
            int i=p.id;
            vector<Site> sites;
            for(auto s:g.sites)
                if(g.bp[2*s.interval].path_ID==i) sites.push_back(s);
            bool bridge=p.n_centromere==1;
            int d=bridge ? 2*sites.size() : (p.is_circle?3:2);
            for(int x=0;x<d;x++){
                int sign=p.is_circle?x-1:2*(x%2)-1;
                local[i].push_back(bridge?log(sites[x/2].weight):(p.is_circle && x==1?log(2.):0.));
                states.emplace_back(i,x);
                bool active=!bridge;
                for(int j=0;j<(int)p.nodes.size();j+=2){
                    int id=p.nodes[j]/2;
                    auto [chr,h,lo,hi]=g.intervals[id];
                    if(!active && sites[x/2].interval==id){
                        active=true;
                        int cut=sites[x/2].after;
                        if(p.nodes[j]%2) hi=cut;
                        else lo=cut+1;
                    }
                    if(active && sign) pieces[chr].push_back({int(states.size())-1,lo,hi,sign,h});
                }
            }
        }
        vector<array<double,2>> coef(states.size());
        for(auto w:g.windows){
            vector<int> touched;
            for(auto z:pieces[w.chr]){
                int overlap=min(z.hi,w.hi)-max(z.lo,w.lo)+1;
                if(overlap<=0) continue;
                auto &a=coef[z.col];
                if(!a[0] && !a[1]) touched.push_back(z.col);
                a[z.hap]+=double(z.sign*overlap)/(w.hi-w.lo+1);
            }
            vector<tuple<int,int,double,double>> tmp;
            for(int col:touched){
                auto [i,x]=states[col];
                auto [a,b]=coef[col];
                coef[col]={};
                double u=(a+b)/w.st, v=(a-b)/w.sc;
                local[i][x]+=w.total/w.st*u-.5*(u*u+v*v);
                double d=w.contrast/w.sc*v;
                interact(i,phase[w.chr],x,0,d);
                interact(i,phase[w.chr],x,1,-d);
                for(auto [j,y,s,t]:tmp){
                    if(i!=j) interact(j,i,y,x,-(u*s+v*t));
                }
                tmp.emplace_back(i,x,u,v);
            }
        }
    }
};
