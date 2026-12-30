#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
using namespace std;
namespace {
constexpr double zero = -INFINITY;
struct Call { int id, sample, bit; double flip, jump; };
struct Site {
    int confirmed;
    double novel, ratio[3], plate[6][3]{}, reset=-1, qc[6]{};
    bool focus=false;
    vector<pair<int,double>> begin;
    vector<int> end;
    vector<Call> calls;
};
struct Edge { int dest, allele; double w; };
struct Step {
    int input, output, degree, site;
    vector<Edge> edges;
    Step(int i, int o, int d, int s=-1):input(i),output(o),degree(d),site(s) {
        edges.reserve(i*d);
    }
    // Convert local log potentials to transitions conditioned on all suffix data.
    void smooth(vector<double>& suffix) {
        vector<double> left(input,zero);
        for(int x=0;x<input;x++){
            Edge* row=edges.data()+x*degree;
            double peak=zero;
            for(int k=0;k<degree;k++){
                row[k].w+=suffix[row[k].dest];
                peak=max(peak,row[k].w);
            }
            if(peak==zero){
                for(int k=0;k<degree;k++) row[k].w=0;
                continue;
            }
            double sum=0;
            for(int k=0;k<degree;k++) sum+=(row[k].w=exp(row[k].w-peak));
            left[x]=peak+log(sum);
            for(int k=0;k<degree;k++) row[k].w/=sum;
        }
        left.swap(suffix);
    }
};
int power(int i){ int d=1; while(i-->0) d*=3; return d; }
vector<Step> build(const vector<Site>& sites,int sharing){
    vector<Step> steps;
    vector<int> active;
    int lanes=sites[0].reset<0 ? 1 : 6;
    auto stride=[&](int id){return lanes*power(find(active.begin(),active.end(),id)-active.begin());};
    int width=1;
    for(int i=0;i<(int)sites.size();i++){
        const auto& s=sites[i];
        if(lanes==6){
            // Row indices reserve the fastest dimension for rack identity.
            auto& rack=steps.emplace_back(width, i ? width : lanes, lanes);
            for(int x=0;x<width;x++) for(int r=0;r<lanes;r++){
                double p=i ? s.reset/6+(x%6==r ? 1-s.reset : 0) : 1./6;
                rack.edges.push_back({x-x%6+r,0,log(p)+s.qc[r]});
            }
            if(!i) width=lanes;
        }
        for(auto [id,bad]:s.begin){
            active.push_back(id);
            auto& op=steps.emplace_back(width,width*3,3);
            for(int x=0;x<width;x++) for(int k=0;k<3;k++)
                op.edges.push_back({x+k*width,0,log(k==2?bad:(1-bad)/2)});
            width*=3;
        }
        for(auto c:s.calls) if(c.jump>0){
            int d=stride(c.id);
            auto& op=steps.emplace_back(width,width,2);
            for(int x=0;x<width;x++){
                int k=x/d%3;
                op.edges.push_back({x,0,k==2?0:log1p(-c.jump)});
                op.edges.push_back({k==2?x:x+(1-2*k)*d,0,k==2?zero:log(c.jump)});
            }
        }
        // Allele code z + 2*de_novo. All templates see the same allele.
        auto& emit=steps.emplace_back(width,width,4,i);
        for(int x=0;x<width;x++) for(int a=0;a<4;a++){
            int z=a%2;
            double w=a>=2?log(s.novel):log1p(-s.novel)+s.ratio[z]+((sharing>>z)&1)*s.ratio[2];
            if(a<2 && lanes>1)
                w+=s.plate[x%6][z]+((sharing>>z)&1)*s.plate[x%6][2];
            if(s.confirmed && a!=s.confirmed-1) w=zero;
            emit.edges.push_back({x,a,w});
        }
        for(auto c:s.calls){
            int d=stride(c.id);
            double ll[3][4];
            for(int k=0;k<3;k++) for(int a=0;a<4;a++){
                int z=a%2;
                bool alt=c.sample==0 ? k==z : c.sample==3 ?
                    (a<2 && k==z && ((sharing>>z)&1)) :
                    (a==c.sample-1 && k==0);
                ll[k][a]=k==2 ? log(.5) : alt==c.bit ? log1p(-c.flip) : log(c.flip);
            }
            for(int x=0;x<width;x++) for(int a=0;a<4;a++) emit.edges[4*x+a].w+=ll[x/d%3][a];
        }
        for(int id:s.end){
            int d=stride(id);
            auto& op=steps.emplace_back(width,width/3,1);
            for(int x=0;x<width;x++) op.edges.push_back({x%d+x/(3*d)*d,0,0});
            active.erase(find(active.begin(),active.end(),id));
            width/=3;
        }
    }
    return steps;
}
using Track=array<double,3>; // paternal, inherited maternal, inherited paternal
double evaluate(const vector<Site>& sites, int h, const vector<vector<pair<int,int>>>& ends,
                const vector<int>& last, vector<double>& out){
    auto steps=build(sites,h);
    vector<double> suffix(steps.back().output,0.);
    for(auto it=steps.rbegin();it!=steps.rend();++it) it->smooth(suffix);
    if(suffix[0]==zero) return zero;
    int n=sites.size();
    vector<double> mass(1,1.);
    vector<vector<Track>> tracks(n);
    vector<int> live;
    // Retain the joint law of the requested origins, including higher moments.
    int bins=1;
    vector<double> hist(1,1.);
    for(auto& op:steps){
        if(op.site<0 || sites[op.site].focus){
            int nb=op.site<0 ? bins : bins*2;
            vector<double> moved(op.output*nb);
            for(int x=0;x<op.input;x++) for(int k=0;k<op.degree;k++){
                const Edge& e=op.edges[x*op.degree+k];
                double* dest=moved.data()+nb*e.dest+bins*(e.allele%2);
                const double* src=hist.data()+x*bins;
                for(int u=0;u<bins;u++) dest[u]+=e.w*src[u];
            }
            bins=nb;
            moved.swap(hist);
        }
        int i=op.site;
        vector<double> next(op.output);
        if(i>=0 && last[i]>i) tracks[i].resize(op.output);
        for(int x=0;x<op.input;x++) for(int k=0;k<op.degree;k++){
            auto e=op.edges[x*op.degree+k];
            double w=mass[x]*e.w;
            next[e.dest]+=w;
            if(i<0) continue;
            int a=e.allele;
            if(a%2) out[i]+=w;
            if(last[i]>i){
                if(a%2) tracks[i][x][0]+=w;
                if(a<2 && h==3) tracks[i][x][1+a]+=w;
            }
            for(auto [j,b]:ends[i]){
                auto& prev=tracks[j][x];
                out[b]+=e.w*(a%2 ? mass[x]-prev[0] : prev[0]);
                if(a<2 && h==3) out[b+1]+=e.w*prev[2-a];
            }
        }
        if(i<0){
            for(int j:live){
                vector<Track> moved(op.output);
                for(int x=0;x<op.input;x++) for(int k=0;k<op.degree;k++){
                    auto e=op.edges[x*op.degree+k];
                    for(int f=0;f<(h==3?3:1);f++) moved[e.dest][f]+=e.w*tracks[j][x][f];
                }
                tracks[j].swap(moved);
            }
        }else{
            live.erase(remove_if(live.begin(),live.end(),[&](int j){return last[j]==i;}),live.end());
            if(last[i]>i) live.push_back(i);
        }
        mass.swap(next);
    }
    for(int x=0;x<(int)hist.size();x++) out[out.size()-bins+x%bins]+=hist[x];
    return suffix[0];
}
}
extern "C" int infer(int n, int m, const int* pairs, const double* data, double* out){
    vector<Site> sites(n);
    for(auto& s:sites){
        s.confirmed=int(*data++); s.novel=*data++;
        double b=*data++, e=*data++;
        for(double& r:s.ratio){
            double d=*data++, a=*data++;
            r=a*(log(b)-log(e))+(d-a)*(log1p(-b)-log1p(-e));
        }
    }
    int bins=1;
    for(auto& s:sites){
        s.focus=*data++>0;
        if(s.focus) bins*=2;
        s.reset=*data++;
        if(s.reset<0) continue;
        for(double& q:s.qc) q=log(*data++);
        double channel[3];
        for(double& r:channel) r=*data++;
        array<int,3> order{0,1,2};
        int k=0;
        do {
            for(int j=0;j<3;j++) s.plate[k][order[j]]=channel[j];
            ++k;
        }while(next_permutation(order.begin(),order.end()));
    }
    int count=int(*data++);
    for(int id=0;id<count;id++){
        int sample=int(*data++);
        double bad=*data++;
        int length=int(*data++);
        for(int j=0;j<length;j++){
            int i=int(*data++), obs=int(*data++);
            double f=*data++, jump=*data++;
            if(!j) sites[i].begin.emplace_back(id,bad);
            sites[i].calls.push_back({id,sample,obs,f,jump});
            if(j+1==length) sites[i].end.push_back(id);
        }
    }
    vector<vector<pair<int,int>>> ends(n);
    vector<int> last(n,-1);
    for(int k=0;k<m;k++){
        int i=pairs[2*k],j=pairs[2*k+1];
        ends[j].emplace_back(i,n+2*k);
        last[i]=max(last[i],j);
    }
    vector<vector<double>> result(4,vector<double>(n+2*m+bins));
    double ll[4], total=0;
    for(int h=0;h<4;h++) ll[h]=evaluate(sites,h,ends,last,result[h]);
    double peak=*max_element(ll,ll+4);
    if(!isfinite(peak)) return 0;
    for(int h=0;h<4;h++){
        double w=exp(ll[h]-peak);
        total+=w;
        for(int i=0;i<n+2*m+bins;i++) out[i]+=w*result[h][i];
    }
    for(int i=0;i<n+2*m+bins;i++) out[i]/=total;
    return 1;
}

// Expected cumulative weighted phase misclassification for an adaptive assay tree.
// Unnormalized probabilities include the probability of reaching this branch.
namespace {
struct Plan {
    int bins, n;
    const int *mask;
    const double *weight;
    double error;
    int parity[15][64]{};
    double root[15]{};

    double cost(const double* mass) const {
        double loss=0;
        for(int k=0;k<n;k++){
            double w[2]={};
            for(int b=0;b<bins;b++) w[parity[k][b]]+=mass[b];
            loss+=weight[k]*min(3*w[0],2*w[1]);
        }
        return loss;
    }

    double visit(int left,int used,const double *mass,bool first=false){
        double best=INFINITY;
        for(int k=0;k<n;k++){
            if(mask[k]&used) continue;
            double v=0;
            for(int y=0;y<2;y++){
                double next[64];
                for(int b=0;b<bins;b++)
                    next[b]=mass[b]*(parity[k][b]==y ? 1-error : error);
                v+=cost(next);
                if(left>1) v+=visit(left-1,used|mask[k],next);
            }
            if(first) root[k]=v;
            best=min(best,v);
        }
        return isfinite(best) ? best : left*cost(mass);
    }
};
}
extern "C" int choose(int bins,int n,const int *mask,const double *weight,double error,
                      int used,const double* mass,int depth){
    Plan p{bins,n,mask,weight,error};
    double total=0;
    for(int b=0;b<bins;b++) total+=mass[b];
    for(int k=0;k<n;k++) for(int b=0;b<bins;b++)
        p.parity[k][b]=__builtin_parity(b & mask[k]);
    double best=p.visit(depth,used,mass,true);
    for(int k=0;k<n;k++) if(!(used&mask[k]) && p.root[k]<=best+1e-8*total) return k;
    return -1;
}
