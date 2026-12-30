// Sparse transportation on observed seed/origin pairs. Every admissible
// descent direction here preserves the two signature histograms.
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
using namespace std;

struct Flow {
    int n;
    const int *cell;
    const double *K;
    vector<double> w, grad;
    vector<int> active, inc[12], pool[32];
    int step[10], best[10], length;
    double delta, change;
    bool reduce, grow, fixed;
    int depth;
    double dot(int i,int j) const { return K[i*n+j]; }
    void refresh(){
        active.clear();
        for(auto &v:inc)v.clear();
        fill(grad.begin(),grad.end(),0.);
        for(int i=0;i<n;++i) if(w[i]>1e-14){
            active.push_back(i);
            inc[cell[i]/4].push_back(i);
            inc[8+cell[i]%4].push_back(i);
            for(int j=0;j<n;++j)grad[j]+=w[i]*dot(i,j);
        }
    }
    // Path goes from a row to a column. Its odd-numbered edges donate
    // mass, its even-numbered edges and the closing history receive.
    void visit(int root,int u,int used,int d,double limit,double slope,double curve){
        if(u>=8){
            for(int j:pool[root*4+u-8]){
                bool fresh=w[j]<=1e-14;
                if((reduce && fresh) || find(step,step+d,j)!=step+d)continue;
                double g=slope+grad[j], h=curve+dot(j,j);
                for(int l=0;l<d;l++)h+=(l%2?2:-2)*dot(j,step[l]);
                double t=(reduce || (fresh&&!grow))?limit:min(limit,-g/max(h,1e-15));
                if(t<=1e-14)continue;
                double val=t*(2*g+t*h);
                if(val<change){
                    change=val;
                    delta=t;
                    copy(step,step+d,best);
                    best[d]=j;
                    length=d+1;
                }
            }
        }
        if(d==depth)return;
        for(int i:inc[u]){
            int v=u<8?8+cell[i]%4:cell[i]/4;
            if(used>>v&1)continue;
            double h=curve+dot(i,i);
            for(int l=0;l<d;l++)h+=((l+d)%2?-2:2)*dot(i,step[l]);
            step[d]=i;
            visit(root,v,used|(1<<v),d+1,d%2?limit:min(limit,w[i]),
                  slope+(d%2?grad[i]:-grad[i]),h);
        }
    }
    bool pivot(bool shrink,bool expand){
        reduce=shrink;grow=expand;
        change=shrink?numeric_limits<double>::infinity():-1e-10;
        length=0;
        depth=fixed?1:(active.size()>16?3:7);
        for(;;){
            for(int r=0;r<8;r++)visit(r,r,1<<r,0,1.,0.,0.);
            if(length || !shrink || depth==7 || fixed)break;
            depth=7;
        }
        if(!length)return false;
        for(int l=0;l<length;l++){
            double &x=w[best[l]];
            x+=(l%2?delta:-delta);
            if(x<1e-14)x=0;
        }
        refresh();
        return true;
    }
    void solve(double *menu){
        grad.resize(n);
        for(int i=0;i<n;i++)pool[cell[i]].push_back(i);
        refresh();
        if(!fixed)while(pivot(true,false)){}
        for(int cap=active.size();cap<=18;cap++){
            for(int it=0;it<32;it++)if(!pivot(false,int(active.size())<cap))break;
            copy(w.begin(),w.end(),menu+cap*n);
        }
    }
};
extern "C" void plan(int n,const int *cell,const double *K,const double *w,double *menu,int fixed){
    Flow f{};
    f.n=n;f.cell=cell;f.K=K;f.w.assign(w,w+n);f.fixed=fixed;
    f.solve(menu);
}
