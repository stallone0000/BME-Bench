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
// Damped log-domain sum-product on all pairwise factors of the exact likelihood.
struct Arc {
    int u,v;
    Table logw;
    Vec msg,proposal;
};
double logsum(const Vec &v){
    double peak=*max_element(v.begin(),v.end()), z=0;
    for(double a:v) z+=exp(a-peak);
    return peak+log(z);
}
void normalize(Vec &v){
    double l=logsum(v);
    for(auto &a:v) a-=l;
}
Probabilities infer(const Genome &g){
    Model m(g);
    vector<Arc> arcs;
    for(int i=0;i<m.n;i++) for(auto &[j,w]:m.pairwise[i]){
        int a=w.size(),b=w[0].size();
        Table rev(b,Vec(a));
        for(int x=0;x<a;x++) for(int y=0;y<b;y++) rev[y][x]=w[x][y];
        arcs.push_back({i,j,rev,Vec(b,-log(b)),Vec(b)});
        arcs.push_back({j,i,w,Vec(a,-log(a)),Vec(a)});
    }
    Table score,mean=m.local;
    for(auto &row:mean) fill(row.begin(),row.end(),0.);
    int samples=0;
    for(int it=0;it<120;it++){
        score=m.local;
        for(auto &e:arcs)
            for(int y=0;y<e.msg.size();y++) score[e.v][y]+=e.msg[y];
        double residual=0;
        for(int j=0;j<arcs.size();j++){
            auto &e=arcs[j];
            auto &back=arcs[j^1].msg;
            Vec t(back.size());
            for(int y=0;y<e.msg.size();y++){
                for(int x=0;x<t.size();x++) t[x]=score[e.u][x]-back[x]+e.logw[y][x];
                e.proposal[y]=logsum(t);
            }
            normalize(e.proposal);
            for(int y=0;y<e.msg.size();y++){
                double diff=e.proposal[y]-e.msg[y];
                residual=max(residual,abs(diff));
                e.proposal[y]=e.msg[y]+.45*diff;
            }
            normalize(e.proposal);
        }
        for(auto &e:arcs) e.msg.swap(e.proposal);
        if(residual<1e-7 || it>=100){
            for(int j=0;j<m.n;j++){
                normalize(score[j]);
                for(int y=0;y<score[j].size();y++) mean[j][y]+=exp(score[j][y]);
            }
            samples++;
        }
        if(residual<1e-7) break;
    }
    for(auto &row:mean) for(double &a:row) a/=samples;
    return mean;
}
