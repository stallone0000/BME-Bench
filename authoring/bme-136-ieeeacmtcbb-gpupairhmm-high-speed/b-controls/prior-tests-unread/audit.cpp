#include "types.hpp"
using namespace std;
struct V { double p=0,g=0; };
V operator+(V a,V b){return {a.p+b.p,a.g+b.g};}
V operator*(V a,double b){return {a.p*b,a.g*b};}
V ex(V a,double b){return {a.p*b,(a.p+a.g)*b};}
struct Row {V m,i,d;};
struct Ref{
    int m;
    double a[129],b[129],d[129],s[129],e[129],lambda[129][5];
    int code(int c)const{return c=='N'?4:(c>>1)&3;}
    Ref(const Read& x):m(x.m){
        auto q=[](int x){return pow(10.,-x/10.);};
        for(int k=1;k<=m;k++){
            int u=k-1;
            d[k]=q(x.ins[u]); s[k]=q(x.del[u]); e[k]=q(x.gap[u]);
            a[k]=1-d[k]-s[k]; b[k]=1-e[k];
            double v=q(x.q[u]);
            for(int y=0;y<5;y++)
                lambda[k][y]=(y==4||x.seq[u]=='N'||code(x.seq[u])==y)?1-v:v/3;
        }
    }
    // Row-major Cartesian alignment. No dependence on the submitted cut.
    V full(const string& h)const{
        Row t[MAXH+1]{};
        for(int j=0;j<=int(h.size());j++) t[j].d.p=1;
        for(int k=1;k<=m;k++){
            Row diag=t[0]; t[0]={};
            for(int j=1;j<=int(h.size());j++){
                Row up=t[j],l=t[j-1];
                t[j].m=(diag.m*a[k]+diag.i*b[k]+diag.d*b[k])*lambda[k][code(h[j-1])];
                t[j].i=up.m*d[k]+ex(up.i,e[k]);
                t[j].d=l.m*s[k]+ex(l.d,e[k]);
                diag=up;
            }
        }
        V z;
        for(int j=1;j<=int(h.size());j++) z=z+t[j].m+t[j].i;
        return z;
    }
    void validate(const Boundary& out,const string& h,bool back)const{
        Row t[129]{};
        V total;
        for(int j=0;j<int(h.size());j++){
            int c=code(h[back?h.size()-1-j:j]);
            if(!back){
                Row diag{{},{},{1,0}};
                for(int k=1;k<=m;k++){
                    Row old=t[k];
                    t[k].m=(diag.m*a[k]+(diag.i+diag.d)*b[k])*lambda[k][c];
                    t[k].i=t[k-1].m*d[k]+ex(t[k-1].i,e[k]);
                    t[k].d=old.m*s[k]+ex(old.d,e[k]);
                    diag=old;
                }
                total=total+t[m].m+t[m].i;
            }else{
                // Expand allowed exits at the new column, then remove within-column
                // insertions from the returned linear functional.
                t[m].m=t[m].m+V{1,0}; t[m].i=t[m].i+V{1,0};
                for(int k=m-1;k>=1;k--){
                    t[k].m=t[k].m+t[k+1].i*d[k+1];
                    t[k].i=t[k].i+ex(t[k+1].i,e[k+1]);
                }
                total=total+t[1].m*(b[1]*lambda[1][c]);
                for(int k=1;k<=m;k++){
                    V mm, gap;
                    if(k<m){
                        V w=t[k+1].m*lambda[k+1][c];
                        mm=w*a[k+1]; gap=w*b[k+1];
                    }
                    t[k]={mm+t[k].d*s[k],gap,gap+ex(t[k].d,e[k])};
                }
            }
        }
        auto check=[&](Weight w,V v){
            auto ok=[](double a,double b){
                return isfinite(a)&&a>=0&&abs(a-b)<=1e-250+1e-7*abs(b);
            };
            if(!ok(w.p,v.p)||!ok(w.count,v.g)) throw runtime_error(back?"right boundary":"left boundary");
        };
        for(int k=1;k<=m;k++){
            check(out.m[k-1],t[k].m); check(out.i[k-1],t[k].i); check(out.d[k-1],t[k].d);
        }
        check(out.total,total);
    }
};
int main(int argc,char** argv)try{
    ifstream src(argv[1]),bin(argv[2],ios::binary);
    auto get=[&](auto& x){
        if(!bin.read((char*)&x,sizeof x)) throw runtime_error("truncated");
    };
    Panel p;
    while(p.load(src)){
        vector<string> parts[2];
        set<string> seen[2];
        long n=0,load[2]{},skew=0;
        for(auto& h:p.hap){
            int k; get(k);
            if(k<1||k>=int(h.size())) throw runtime_error("cut");
            n+=h.size(); skew+=abs(2*k-int(h.size()));
            for(int i:{0,1}){
                auto s=i?h.substr(k):h.substr(0,k);
                if(seen[i].insert(s).second){
                    parts[i].push_back(s); load[i]+=s.size();
                }
            }
        }
        long idle=0;
        for(auto& side:parts){
            vector<int> v;
            for(auto& s:side) v.push_back(s.size());
            sort(v.rbegin(),v.rend());
            for(int j=0;j<int(v.size());j++) idle+=v[j/4*4]-v[j];
        }
        vector<Ref> refs;
        refs.reserve(p.reads.size());
        long depth=0;
        for(auto& r:p.reads){refs.emplace_back(r);depth+=r.m;}
        for(int i:{0,1}) for(auto& ref:refs) for(auto& h:parts[i]){
            Boundary w; get(w); ref.validate(w,h,i);
        }
        for(auto& ref:refs) for(auto& h:p.hap){
            Answer x; get(x);
            V v=ref.full(h);
            if(!(isfinite(x.log10p)&&isfinite(x.mean)&&x.mean>=0&&v.p>0&&
                 abs(x.log10p-log10(v.p/h.size()))<=1e-7&&abs(x.mean-v.g/v.p)<=1e-7))
                throw runtime_error("joined answer");
        }
        cout<<load[0]*depth<<" "<<load[1]*depth<<" "<<n*depth<<" "
            <<(parts[0].size()+parts[1].size())*refs.size()<<" "<<p.hap.size()*refs.size()
            <<" "<<skew*depth<<" "<<idle*depth<<"\n";
    }
    if(bin.peek()!=EOF) throw runtime_error("trailing bytes");
}catch(const exception& e){cerr<<"audit failure: "<<e.what()<<"\n";return 1;}
