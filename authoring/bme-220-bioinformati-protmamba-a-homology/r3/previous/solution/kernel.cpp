#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int D=13, W=320;
constexpr double mix=0.7071067811865475244, rho=.985;
struct Sample { double x,a[3],b[3],c[3]; };
struct Pair { Sample s[2]; };
struct Weight { double read,tail,checkpoint,shared,preview,full; };
struct Vec { double v[D]; };
struct Matrix {
    double h[D][D];
    void add(double scale, Vec a) {
        for(int i=0;i<D;i++) for(int j=0;j<D;j++)
            h[i][j]+=scale*a.v[i]*a.v[j];
    }
    Vec times(Vec a) const {
        Vec b{};
        for(int i=0;i<D;i++) for(int j=0;j<D;j++)
            b.v[i]+=h[i][j]*a.v[j];
        return b;
    }
};
double dot(Vec a,Vec b) {
    double r=0;
    for(int i=0;i<D;i++) r+=a.v[i]*b.v[i];
    return r;
}

// State layout: each lane contributes three preview and three full
// components. Component 12 is downstream of both full readouts.
Matrix backward(Matrix h, const Pair& p, Weight w) {
    Vec decay{}, merge{};
    decay.v[12]=rho;
    h.h[12][12]+=1.35*w.shared+w.tail;
    for(int l=0;l<2;l++){
        Vec obs{};
        const Sample& s=p.s[l];
        for(int j=0;j<3;j++){
            int i=6*l+j;
            decay.v[i]=decay.v[i+3]=s.a[j];
            h.h[i][i]+=.46+w.tail;
            h.h[i+3][i+3]+=1.+w.tail;
            h.h[i][i]+=w.checkpoint;
            h.h[i+3][i+3]+=w.checkpoint;
            h.h[i][i+3]-=w.checkpoint;
            h.h[i+3][i]-=w.checkpoint;
            obs.v[i+3]=s.c[j];
            merge.v[i+3]=mix*s.c[j];
        }
        obs.v[12]=.65;
        if(w.read) h.add(w.read,obs);
    }
    // Pull back through the downstream integrator.
    Vec col{};
    for(int i=0;i<D;i++) col.v[i]=h.h[i][12];
    for(int i=0;i<D;i++) for(int j=0;j<D;j++)
        h.h[i][j]+=merge.v[i]*col.v[j]+merge.v[j]*col.v[i]
                   +col.v[12]*merge.v[i]*merge.v[j];

    // Relax an integer change and a separately regularized enhancement
    // in each lane. Eliminate each scalar by completing the square.
    for(int l=0;l<2;l++) for(int plane=0;plane<2;plane++){
        Vec b{};
        for(int j=0;j<3;j++){
            if(!plane) b.v[6*l+j]=p.s[l].b[j];
            b.v[6*l+j+3]=p.s[l].b[j];
        }
        auto g=h.times(b);
        h.add(-1./(dot(g,b)+(plane?32.:.23)),g);
    }
    for(int i=0;i<D;i++) for(int j=0;j<D;j++)
        h.h[i][j]*=decay.v[i]*decay.v[j];
    return h;
}

// A cache sample has one scalar output per lane. Pull its read vector
// through the diagonal transitions, then enumerate the remaining short
// suffix of possible innovations. Dropping other costs gives a lower bound.
struct Cache {
    double axis[3]{};
    std::vector<double> residuals;
    int plane;
    double price;

    void setup(const Pair* data,int l,int t,int end,bool full,double weight) {
        plane=full?3:0;
        price=weight;
        for(int j=0;j<3;j++) axis[j]=data[end+16].s[l].c[j];
        residuals.push_back(0.);
        for(int i=end;i>t;i--){
            auto& s=data[i].s[l];
            double gain=0;
            for(int j=0;j<3;j++){
                gain+=axis[j]*s.b[j];
                axis[j]*=s.a[j];
            }
            int count=residuals.size();
            double f=s.x-std::floor(s.x);
            if(!f) continue;
            for(int k=0;k<count;k++){
                residuals[k]+=gain*f;
                residuals.push_back(residuals[k]-gain);
                if(full) residuals.push_back(residuals[k]-.5*gain);
            }
        }
        std::sort(residuals.begin(),residuals.end());
    }
    double estimate(const double* y,const double* shift) const {
        double x=0;
        for(int j=0;j<3;j++) x+=axis[j]*(y[plane+j]+shift[plane+j]);
        auto it=std::lower_bound(residuals.begin(),residuals.end(),x);
        double d=it==residuals.end()?1.e10:*it-x;
        if(it!=residuals.begin()) d=std::min(d,x-it[-1]);
        return price*d*d;
    }
};

struct Step { short prev; int8_t code[2]; };
struct Path { Vec y; double cost; int used[2]; };
struct Candidate {
    double rank, cost;
    int prev, a, b;
    bool operator<(const Candidate& other) const { return rank<other.rank; }
};
double square(double x){return x*x;}
struct Choice { Vec shift; double read; int code; };

struct Options {
    Choice c[2][3]{};
    int count[2];
    Options(const Pair& p){
        for(int l=0;l<2;l++){
            auto& s=p.s[l];
            double lo=std::floor(s.x);
            count[l]=(lo==s.x ? 1:3);
            for(int k=0;k<count[l];k++){
                auto& a=c[l][k];
                a.code=int(2*lo)+k;
                for(int j=0;j<3;j++){
                    int i=6*l+j;
                    a.shift.v[i]=s.b[j]*(lo+(k==2)-s.x);
                    a.shift.v[i+3]=s.b[j]*(lo+.5*k-s.x);
                    a.read+=s.c[j]*a.shift.v[i+3];
                }
                a.shift.v[12]=mix*a.read;
            }
        }
    }
};
}

extern "C" void quantize(int n,const Pair* data,const Weight* w,int8_t* out) {
    std::vector<Matrix> suffix(n);
    for(int t=n-1;t>0;t--) suffix[t-1]=backward(suffix[t],data[t],w[t]);
    std::vector<Step> trace(n*W);
    Path paths[W]{}, advanced[W]{};
    int size=1;
    for(int t=0;t<n;t++){
        auto& p=data[t];
        const Matrix& h=suffix[t];
        Options opt(p);
        int end=t+(11-t%8)%8;
        bool active=end>=11 && end+16<n && end-t<=5;
        Cache queries[2];
        if(active) for(int l=0;l<2;l++){
            bool full=end%16==3;
            queries[l].setup(data,l,t,end,full,8000.*(full?w[t].full:w[t].preview));
        }
        int left=std::min(31-t%32,n-t-1);
        // Value of unspent refinement capacity decays near the end of a tile.
        double scarcity[5]{};
        for(int i=3;i>=0;i--)
            scarcity[i]=scarcity[i+1]-.36*std::min(1.,left/(7.*(4-i)));
        double quadratic[3][3];
        for(int a=0;a<opt.count[0];a++) for(int b=0;b<opt.count[1];b++){
            Vec s;
            for(int j=0;j<D;j++) s.v[j]=opt.c[0][a].shift.v[j]+opt.c[1][b].shift.v[j];
            quadratic[a][b]=dot(s,h.times(s));
        }
        Candidate list[9*W];
        int num=0;
        for(int i=0;i<size;i++){
            auto& prev=paths[i];
            Path& next=advanced[i];
            Vec& y=next.y;
            double r[2]{};
            for(int l=0;l<2;l++){
                next.used[l]=t%32 ? prev.used[l]:0;
                for(int j=0;j<3;j++){
                    int d=6*l+j;
                    y.v[d]=prev.y.v[d]*p.s[l].a[j];
                    y.v[d+3]=prev.y.v[d+3]*p.s[l].a[j];
                    r[l]+=p.s[l].c[j]*y.v[d+3];
                }
            }
            y.v[12]=rho*prev.y.v[12]+mix*(r[0]+r[1]);
            // Share a single matrix-vector product between all sibling paths.
            Vec g=h.times(y);
            double base=dot(g,y);
            double stage[2][3],rank[2][3];
            for(int l=0;l<2;l++) for(int k=0;k<opt.count[l];k++){
                auto& s=opt.c[l][k].shift;
                double coarse=0, fine=0, gap=0, peak=0;
                for(int j=0;j<3;j++){
                    int d=6*l+j;
                    double u=y.v[d]+s.v[d], v=y.v[d+3]+s.v[d+3];
                    coarse+=u*u;
                    fine+=v*v;
                    gap+=square(u-v);
                    peak=std::max({peak,std::abs(u),std::abs(v)});
                }
                stage[l][k]=(.46+w[t].tail)*coarse+(1.+w[t].tail)*fine+w[t].checkpoint*gap
                            +100000*square(std::max(0.,peak-1.235));
                int used=next.used[l]+(k==1);
                rank[l][k]=2*dot(g,s)+(used<=4 ? scarcity[used]:0);
                if(active){
                    double value=queries[l].estimate(y.v+6*l,s.v+6*l);
                    if(t==end) stage[l][k]+=value;
                    else rank[l][k]+=std::min(120., value);
                }
            }
            for(int a=0;a<opt.count[0];a++) for(int b=0;b<opt.count[1];b++){
                if((a==1 && next.used[0]==4)||(b==1 && next.used[1]==4)) continue;
                double u=r[0]+opt.c[0][a].read, v=r[1]+opt.c[1][b].read;
                double z=rho*prev.y.v[12]+mix*(u+v);
                double cost=prev.cost+stage[0][a]+stage[1][b]+(1.35*w[t].shared+w[t].tail)*z*z
                    +w[t].read*(square(u+.65*z)+square(v+.65*z))
                    +100000*square(std::max(0.,std::abs(z)-1.235));
                double score=cost+base+rank[0][a]+rank[1][b]+quadratic[a][b];
                list[num++]={score,cost,i,a,b};
            }
        }
        if(num>W) std::nth_element(list,list+W,list+num);
        size=std::min(num,W);
        for(int i=0;i<size;i++){
            auto c=list[i];
            auto& x=paths[i];
            x=advanced[c.prev];
            x.cost=c.cost;
            Step& step=trace[t*W+i];
            step.prev=c.prev;
            for(int l=0;l<2;l++){
                int k=l ? c.b:c.a;
                auto& o=opt.c[l][k];
                step.code[l]=o.code;
                x.used[l]+=(k==1);
                for(int j=6*l;j<6*l+6;j++) x.y.v[j]+=o.shift.v[j];
                x.y.v[12]+=o.shift.v[12];
            }
        }
    }
    int best=0;
    for(int i=1;i<size;i++) if(paths[i].cost<paths[best].cost) best=i;
    for(int t=n-1;t>=0;t--){
        Step s=trace[t*W+best];
        out[2*t]=s.code[0];
        out[2*t+1]=s.code[1];
        best=s.prev;
    }
}
