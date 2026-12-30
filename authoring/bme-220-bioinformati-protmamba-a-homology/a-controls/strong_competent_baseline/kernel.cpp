#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int D=19, W=384;
constexpr double mix=0.7071067811865475244, rho=.985;
struct Sample { double x,a[3],b[3],c[3]; };
struct Pair { Sample s[2]; };
struct Weight { double read,tail,checkpoint,full; };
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

// Per pair: preview and full at [0,12), live at [12,18), downstream at 18.
Matrix backward(Matrix h, const Pair& p, Weight w) {
    Vec decay{}, merge{};
    decay.v[18]=rho;
    h.h[18][18]+=2.4+w.tail;
    for(int l=0;l<2;l++){
        Vec obs{};
        const Sample& s=p.s[l];
        for(int j=0;j<3;j++){
            int i=6*l+j, m=12+3*l+j;
            decay.v[i]=decay.v[i+3]=decay.v[m]=s.a[j];
            h.h[m][m]+=1.+w.tail;
            for(int k:{i,i+3}){
                h.h[k][k]+=.32+w.tail+w.checkpoint;
                h.h[m][m]+=w.checkpoint;
                h.h[k][m]-=w.checkpoint;
                h.h[m][k]-=w.checkpoint;
            }
            obs.v[m]=s.c[j];
            merge.v[m]=mix*s.c[j];
        }
        obs.v[18]=.65;
        if(w.read) h.add(w.read,obs);
    }
    // Pull back through the downstream integrator.
    Vec col{};
    for(int i=0;i<D;i++) col.v[i]=h.h[i][18];
    for(int i=0;i<D;i++) for(int j=0;j<D;j++)
        h.h[i][j]+=merge.v[i]*col.v[j]+merge.v[j]*col.v[i]
                   +col.v[18]*merge.v[i]*merge.v[j];

    // Relax an integer change and a separately regularized enhancement
    // in each lane. Eliminate each scalar by completing the square.
    for(int l=0;l<2;l++) for(int plane=0;plane<2;plane++){
        Vec b{};
        for(int j=0;j<3;j++){
            if(!plane) b.v[6*l+j]=p.s[l].b[j];
            if(!plane || w.full) b.v[12+3*l+j]=p.s[l].b[j];
            b.v[6*l+j+3]=p.s[l].b[j];
        }
        auto g=h.times(b);
        h.add(-1./(dot(g,b)+(plane?350.:.23)),g);
    }
    for(int i=0;i<D;i++) for(int j=0;j<D;j++)
        h.h[i][j]*=decay.v[i]*decay.v[j];
    return h;
}

struct Step { short prev; int8_t code[2]; };
struct Path { Vec y; double cost, rank; int used[2], first, second; };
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
    Options(const Pair& p,bool full){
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
                    a.shift.v[12+3*l+j]=a.shift.v[i+(full?3:0)];
                    a.read+=s.c[j]*a.shift.v[12+3*l+j];
                }
                a.shift.v[18]=mix*a.read;
            }
        }
    }
};

// Branch between snapshot times, carrying both tile counters and all states.
struct Beam {
    Path root{};
    Path paths[W]{}, advanced[W]{};
    Step trace[16][W];
    int size;

    void extend(int n, const Pair* data, const Weight* w, const Matrix* suffix,
                int start, int stop) {
        size=1;
        paths[0]=root;
        paths[0].cost=0;
        Path endpoints[W];
        int count=0;
        int horizon=std::min(n,stop+2);
        for(int t=start;t<horizon;t++){
            if(t==stop){
                count=size;
                std::copy_n(paths,count,endpoints);
            }
            auto& p=data[t];
            const Matrix& h=suffix[t];
            Options opt(p,w[t].full);
            int left=std::min(31-t%32,n-t-1);
            // Value of unspent refinement capacity decays near the end of a tile.
            double scarcity[5]{};
            for(int i=3;i>=0;i--)
                scarcity[i]=scarcity[i+1]-.12*std::min(1.,left/(7.*(4-i)));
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
                next.first=prev.first;
                next.second=prev.second;
                double r[2]{};
                for(int l=0;l<2;l++){
                    next.used[l]=t%32 ? prev.used[l]:0;
                    for(int j=0;j<3;j++){
                        int d=6*l+j;
                        y.v[d]=prev.y.v[d]*p.s[l].a[j];
                        y.v[d+3]=prev.y.v[d+3]*p.s[l].a[j];
                        int m=12+3*l+j;
                        y.v[m]=prev.y.v[m]*p.s[l].a[j];
                        r[l]+=p.s[l].c[j]*y.v[m];
                    }
                }
                y.v[18]=rho*prev.y.v[18]+mix*(r[0]+r[1]);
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
                        double live=y.v[12+3*l+j]+s.v[12+3*l+j];
                        coarse+=u*u+v*v;
                        fine+=live*live;
                        gap+=square(u-live)+square(v-live);
                        peak=std::max({peak,std::abs(u),std::abs(v),std::abs(live)});
                    }
                    stage[l][k]=(.32+w[t].tail)*coarse+(1.+w[t].tail)*fine+w[t].checkpoint*gap
                                +100000*square(std::max(0.,peak-1.235));
                    int used=next.used[l]+(k==1);
                    rank[l][k]=2*dot(g,s)+(used<=4 ? scarcity[used]:0);
                }
                for(int a=0;a<opt.count[0];a++) for(int b=0;b<opt.count[1];b++){
                    if((a==1 && next.used[0]==4)||(b==1 && next.used[1]==4)) continue;
                    // Store the token after each issue. Age eight releases a slot.
                    if((a==1)+(b==1)+(prev.first>t-7 && prev.first>0)+(prev.second>t-7 && prev.second>0)>2) continue;
                    double u=r[0]+opt.c[0][a].read, v=r[1]+opt.c[1][b].read;
                    double z=rho*prev.y.v[18]+mix*(u+v);
                    double cost=prev.cost+stage[0][a]+stage[1][b]+(2.4+w[t].tail)*z*z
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
                x.rank=c.rank;
                Step& step=trace[t-start][i];
                step.prev=c.prev;
                for(int l=0;l<2;l++){
                    int k=l ? c.b:c.a;
                    auto& o=opt.c[l][k];
                    step.code[l]=o.code;
                    if(k==1){ x.first=x.second; x.second=t+1; x.used[l]++; }
                    for(int j=12+3*l;j<15+3*l;j++) x.y.v[j]+=o.shift.v[j];
                    for(int j=6*l;j<6*l+6;j++) x.y.v[j]+=o.shift.v[j];
                    x.y.v[18]+=o.shift.v[18];
                }
            }
        }
        if(count){
            // Use best discrete continuations to correct the endpoint estimate.
            // Fall back to the relaxation plus the pruning threshold for endpoints
            // whose descendants have all left the beam.
            double continuation[W];
            std::fill_n(continuation,count,1.e90);
            double worst=0.,lowest=1.e90;
            for(int i=0;i<size;i++){
                int r=i;
                for(int t=horizon-1;t>=stop;t--) r=trace[t-start][r].prev;
                continuation[r]=std::min(continuation[r],paths[i].rank);
                worst=std::max(worst,paths[i].rank);
                lowest=std::min(lowest,endpoints[r].rank);
            }
            for(int i=0;i<count;i++){
                paths[i]=endpoints[i];
                double future=continuation[i];
                if(future>1.e89) future=worst+std::max(0.,paths[i].rank-lowest);
                paths[i].rank=.13*paths[i].rank+.87*future;
            }
            size=count;
        }
    }
    void commit(int start,int stop,int best,int8_t* out){
        root=paths[best];
        for(int t=stop-1;t>=start;t--){
            Step s=trace[t-start][best];
            out[2*t]=s.code[0];
            out[2*t+1]=s.code[1];
            best=s.prev;
        }
    }
};

// A single preview endpoint can have many distinct refinement histories.
// Keep the cheapest representative before forming partial sums.
struct Point { double value, delta, cost; int index; };
using List=std::vector<Point>;
List shortlist(const Beam& b,const Pair& query,const Vec& old,int plane,int limit){
    List v, unique;
    for(int i=0;i<b.size;i++){
        double x=0,d=0;
        for(int l=0;l<2;l++) for(int j=0;j<3;j++)
        {
            int m=12+3*l+j;
            d+=query.s[l].b[j]*(b.paths[i].y.v[m]-.4*old.v[m]);
            x+=query.s[l].c[j]*b.paths[i].y.v[6*l+plane+j];
        }
        v.push_back({x/std::sqrt(12.),d/std::sqrt(12.),b.paths[i].rank,i});
    }
    std::sort(v.begin(),v.end(),[](Point a,Point b){return a.cost<b.cost;});
    for(auto a:v){
        bool duplicate=false;
        for(auto u:unique) if(u.value==a.value && u.delta==a.delta) duplicate=true;
        if(duplicate) continue;
        a.cost-=v.front().cost;
        unique.push_back(a);
        if(int(unique.size())==limit) break;
    }
    return unique;
}
List triples(const List* lists){
    List v;
    v.reserve(lists[0].size()*lists[1].size()*lists[2].size());
    for(auto a:lists[0]) for(auto b:lists[1]) for(auto c:lists[2])
        v.push_back({a.value+b.value+c.value,a.delta+b.delta+c.delta,a.cost+b.cost+c.cost,
                     (a.index*W+b.index)*W+c.index});
    return v;
}

// Join two three-pair tables. Visit buckets around the opposite projection.
// Nonnegative local cost gaps bound the search radius for a better join.
Point join(const List* lists, double price, int* choice){
    auto left=triples(lists),right=triples(lists+3);
    Point best{0.,0.,1e100,0};
    int other=0;
    constexpr int slots=32768;
    int head[slots];
    std::vector<int> next(right.size());
    for(double width=std::sqrt(12./price);;width*=8){
        std::fill_n(head,slots,-1);
        auto bucket=[](int x,int y){return (x*73856093u ^ y*19349663u) & (slots-1);};
        auto bin=[&](double x){return int(std::floor(x/width));};
        for(int i=0;i<int(right.size());i++){
            int k=bucket(bin(right[i].value),bin(right[i].delta));
            next[i]=head[k]; head[k]=i;
        }
        for(auto a:left){
            if(a.cost>=best.cost) continue;
            int k=bin(-a.value),h=bin(-a.delta);
            for(int d=-1;d<=1;d++) for(int e=-1;e<=1;e++){
                for(int i=head[bucket(k+d,h+e)];i>=0;i=next[i]){
                    auto b=right[i];
                    double x=a.value+b.value;
                    double y=a.delta+b.delta;
                    double score=a.cost+b.cost+price*(x*x+y*y);
                    if(score<best.cost){
                        best={x,y,score,a.index};
                        other=b.index;
                    }
                }
            }
        }
        if(best.cost<=price*width*width || width>16.) break;
    }
    for(int i=2;i>=0;i--){
        choice[i]=best.index%W; best.index/=W;
        choice[i+3]=other%W; other/=W;
    }
    return best;
}
}

extern "C" void quantize(int n,const Pair* data,const Weight* w,int8_t* out) {
    std::vector<Matrix> suffix(6*n);
    Beam beam[6];
    Vec cache[4][6]{};
    List lists[6];
    int choice[6]{};
    double price[2]={4.e6,4.e6};
    double balance[2]{};
    #pragma omp parallel num_threads(2)
    {
        #pragma omp for
        for(int p=0;p<6;p++)
            for(int t=0;t<n;t++){
                // Two-step receding quadratic terminal model with a persistent
                // disagreement charge to hedge the next mode transition.
                Matrix h{};
                for(int l=0;l<2;l++) for(int k=0;k<6;k++){
                    Vec diff{};
                    diff.v[6*l+k]=1.;
                    diff.v[12+3*l+k%3]=-1.;
                    h.add(38.,diff);
                }
                h.h[18][18]=3.;
                for(int r=std::min(n-1,t+2);r>t;r--) h=backward(h,data[p*n+r],w[r]);
                suffix[p*n+t]=h;
            }
        for(int start=0;start<n;){
            int stop=std::min(n,start?start+8:12);
            int q=stop-1+16;
            int slot=(stop/8)%4;
            int full=(q%16==3);
            #pragma omp for
            for(int p=0;p<6;p++){
                auto& b=beam[p];
                b.extend(n,data+p*n,w,suffix.data()+p*n,start,stop);
                if(q<n) lists[p]=shortlist(b,data[p*n+q],cache[slot][p],3*full,20);
                else {
                    choice[p]=0;
                    for(int i=1;i<b.size;i++)
                        if(b.paths[i].rank<b.paths[choice[p]].rank) choice[p]=i;
                }
            }
            #pragma omp single
            {
                if(q<n){
                    auto best=join(lists,price[full],choice);
                    if(std::hypot(best.value,best.delta)>.0013){
                        for(int p=0;p<6;p++)
                            lists[p]=shortlist(beam[p],data[p*n+q],cache[slot][p],3*full,32);
                        best=join(lists,price[full],choice);
                    }
                    // Minimize local distortion subject to separate average
                    // squared-error budgets for the two clocks. The sign of
                    // the current excess sets the next log-price change.
                    balance[full]+=(square(best.value)+square(best.delta))/2.e-7-1.;
                    price[full]=4.e6*std::exp(std::clamp(.085*balance[full],-2.,2.));
                }
                for(int p=0;p<6;p++)
                {
                    beam[p].commit(start,stop,choice[p],out+2*p*n);
                    cache[slot][p]=beam[p].root.y;
                }
            }
            start=stop;
        }
    }
}
