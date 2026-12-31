#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
using namespace std;

struct Candidate {
    int label[14],type[14];
    unsigned long long lo=0,hi=0;
    double linear=0;
};

extern "C" void optimize(int n,int poses,int count,double bw,double *gram,
    double *linear,double *cost,double *bond,int *k,int *g,int *h,int *l,int *out){
    mt19937 gen(1529);
    auto pick=[&](int m){return int((uint64_t(gen())*m)>>32);};
    int width=n*poses;
    vector<Candidate> pool(count);
    for(int s=0;s<count;s++){
        auto &x=pool[s];
        for(int i=0,d=0;i<n;i++){
            int a=l[s*n+i];
            x.label[i]=h[s]*n+a;
            x.type[i]=k[a];
            x.linear+=linear[i*width+x.label[i]];
            for(int j=0;j<i;j++,d++)if(g[a*n+l[s*n+j]]){
                (d<64?x.lo:x.hi)|=1ull<<(d%64);
                x.linear+=2*bw*(1-16*bond[i*n+j]);
            }
        }
    }
    auto paircost=[&](const Candidate &x,const Candidate &y){
        double sum=2*bw*(__builtin_popcountll(x.lo&y.lo)+__builtin_popcountll(x.hi&y.hi));
        for(int i=0;i<n;i++)sum+=gram[x.label[i]*width+y.label[i]];
        return 2*sum;
    };
    // Cache cross terms for active particles, then update their sum
    // after a whole-path replacement.
    vector<double> cross(8*count),lin(count);
    int slots[8],cnt[14][13]={};
    double diff[14][13][8];
    for(int i=0;i<n;i++)for(int a=0;a<13;a++)for(int m=0;m<8;m++){
        double *c=cost+(i*13+a)*9;
        diff[i][a][m]=c[m+1]-c[m];
    }
    double best=INFINITY;
    for(int restart=0;restart<6;restart++){
        for(auto &row:cnt)fill_n(row,13,0);
        fill(cross.begin(),cross.end(),0);
        for(int s=0;s<count;s++)lin[s]=pool[s].linear;
        double value=0;
        for(int step=0;step<48;step++){
            int j=step%8,prev=step<8?-1:slots[j];
            double *row=cross.data()+j*count;
            if(prev>=0){
                for(int i=0;i<n;i++)cnt[i][pool[prev].type[i]]--;
                for(int s=0;s<count;s++)lin[s]-=row[s];
            }
            auto score=[&](int s){
                double q=lin[s];
                for(int i=0;i<n;i++){
                    int a=pool[s].type[i];
                    q+=diff[i][a][cnt[i][a]];
                }
                return q;
            };
            if(prev>=0)value-=score(prev);
            int add=pick(count);
            double low=INFINITY;
            if(step>=8 || restart==0){
                for(int s=0;s<count;s++){
                    double q=score(s);
                    if(q<low){low=q;add=s;}
                }
            }
            value+=score(add);
            slots[j]=add;
            for(int i=0;i<n;i++)cnt[i][pool[add].type[i]]++;
            if(add!=prev)for(int s=0;s<count;s++)row[s]=paircost(pool[add],pool[s]);
            for(int s=0;s<count;s++)lin[s]+=row[s];
            if(step>=7 && value<best){
                best=value;
                copy_n(slots,8,out);
            }
        }
    }
}
