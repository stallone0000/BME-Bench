#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>
#include <numeric>
using namespace std;

// Cache partition sums, raw moments and the full-response targets.
constexpr int T=5;
struct Term {double z,x,y;};
struct Node {
    Term s[T];
    double m[T],v[T],loss;
    void update(const Term* add,const Term* sub) {
        double d=0;
        for(int j=0;j<T;j++) {
            Term &q=s[j];
            q.z+=add[j].z-sub[j].z;
            q.x+=add[j].x-sub[j].x;
            q.y+=add[j].y-sub[j].y;
            double inv=1/q.z, a=q.x*inv, b=q.y*inv-a*a;
            d+=(a-m[j])*(a-m[j])+.55*(b-v[j])*(b-v[j]);
        }
        loss=d;
    }
};
struct Edge {int i,j;};
extern "C" void design(int n,int k,double *x,double *y,double c,double d,
                       unsigned char *out,int steps,int restarts) {
    int count=n*k;
    vector<array<Term,T>> cache(2*n*n);
    vector<Node> base(2*n);
    auto terms=[&](int i,int j){return cache[i*n+j].data();};
    for(int i=0;i<2*n;i++)
        for(int t=0;t<T;t++) {
            double *src=(i<n?x:y)+t*n,*dst=(i<n?y:x)+t*n;
            Term total{};
            for(int j=0;j<n;j++){
                double r=dst[j], w=exp((i<n?c:d)*src[i%n]*r);
                terms(i,j)[t]={w,w*r,w*r*r};
                total.z+=w;total.x+=w*r;total.y+=w*r*r;
            }
            double m=total.x/total.z;
            base[i].m[t]=m;
            base[i].v[t]=total.y/total.z-m*m;
        }
    Term zero[T]{};
    mt19937 gen(8712);
    auto index=[&](int l){return int((uint64_t(gen())*l)>>32);};
    double best=1e50;
    for(int rep=0;rep<restarts;rep++){
        auto state=base;
        vector<int> perm(n),p(n),deg(2*n,k);
        iota(perm.begin(),perm.end(),0);p=perm;
        shuffle(perm.begin(),perm.end(),gen);shuffle(p.begin(),p.end(),gen);
        vector<unsigned char> mask(n*n);
        vector<Edge> edges;
        for(int i=0;i<n;i++)for(int h=0;h<k;h++){
            int a=p[i],b=perm[(i+h)%n];
            mask[a*n+b]=1;
            edges.push_back({a,b});
            state[a].update(terms(a,b),zero);
            state[n+b].update(terms(n+b,a),zero);
        }
        double loss=0;
        for(auto &s:state)loss+=s.loss;
        double temp=.09;
        double cool=exp(-6.0/(steps*.93));
        for(int it=0;it<steps;it++){
            temp*=cool;
            Edge &e=edges[index(count)], &f=edges[index(count)];
            auto [a,b]=e;
            auto [h,l]=f;
            int kind=index(4);
            if(kind==1)h=a;
            if(kind==2)l=b;
            if(kind==3){h=index(n);l=index(n);}
            bool swap_pair=kind==0;
            if(swap_pair){
                if(mask[a*n+l]||mask[h*n+b])continue;
            }else{
                if(mask[h*n+l]||(a!=h&&(deg[a]<=4||deg[h]>=16))||
                                  (b!=l&&(deg[b+n]<=4||deg[l+n]>=16)))continue;
            }
            int ids[4]={a,n+b,h,n+l};
            Node cand[4];
            double diff=0;
            auto change=[&](int z,int plus,int minus){
                int i=ids[z]; cand[z]=state[i];
                cand[z].update(plus<0?zero:terms(i,plus),minus<0?zero:terms(i,minus));
                diff+=cand[z].loss-state[i].loss;
            };
            change(0,swap_pair||a==h?l:-1,b);
            change(1,swap_pair||b==l?h:-1,a);
            if(a!=h) change(2,swap_pair?b:l,swap_pair?l:-1);
            if(b!=l) change(3,swap_pair?a:h,swap_pair?h:-1);
            if(diff>0&&(it>=steps*.93||gen()>=4294967296.*exp(-diff/temp)))continue;
            state[a]=cand[0];state[n+b]=cand[1];
            if(a!=h)state[h]=cand[2];
            if(b!=l)state[n+l]=cand[3];
            mask[a*n+b]=0;
            if(swap_pair){
                mask[h*n+l]=0;
                mask[h*n+b]=mask[a*n+l]=1;
                e.j=l;f.j=b;
            }else{
                mask[h*n+l]=1;
                deg[a]--;deg[h]++;deg[n+b]--;deg[n+l]++;
                e={h,l};
            }
            loss+=diff;
            if(loss<best){best=loss;copy(mask.begin(),mask.end(),out);}
        }
    }
}
