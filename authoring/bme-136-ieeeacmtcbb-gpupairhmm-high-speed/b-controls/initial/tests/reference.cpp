#include <bits/stdc++.h>
using namespace std;
struct W {
    double p=0,c=0;
    W operator+(W b)const{return {p+b.p,c+b.c};}
    W operator*(double x)const{return {p*x,c*x};}
    W extend(double x)const{return {p*x,(c+p)*x};}
};
struct Cell { W m,i,d; };
struct Record { W m[128],i[128],d[128],total; };
static_assert(sizeof(Record)==6160);
struct Read {
    string seq;
    double q[129],a[129],b[129],e[129];
    void load(istream& in){
        in>>seq;
        for(auto arr:{q,a,b,e}){
            string s; in>>s;
            for(int k=0;k<int(s.size());k++) arr[k+1]=pow(10.,(33-s[k])/10.);
        }
    }
    double emission(int k,char h)const{
        char x=seq[k-1];
        return (x==h||x=='N'||h=='N')?1-q[k]:q[k]/3;
    }
    // Full prefix paths, sweeping down each successive column.
    Record forward(const string& h)const{
        Record r{};
        int n=seq.size();
        for(char x:h){
            Cell diagonal{{},{},{1,0}};
            for(int k=1;k<=n;k++){
                Cell prev{r.m[k-1],r.i[k-1],r.d[k-1]};
                r.m[k-1]=(diagonal.m*(1-a[k]-b[k])+(diagonal.i+diagonal.d)*(1-e[k]))*emission(k,x);
                if(k>1) r.i[k-1]=r.m[k-2]*a[k]+r.i[k-2].extend(e[k]);
                r.d[k-1]=prev.m*b[k]+prev.d.extend(e[k]);
                diagonal=prev;
            }
            r.total=r.total+r.m[n-1]+r.i[n-1];
        }
        return r;
    }
    // full includes stops and vertical moves. Only horizontal and diagonal
    // contributions are exported at the fragment edge.
    Record reverse(const string& h)const{
        Record r{};
        int n=seq.size();
        Cell full[129]{};
        full[n].m=full[n].i={1,0};
        for(int k=n-1;k>=1;k--){
            full[k].m=full[k+1].i*a[k+1];
            full[k].i=full[k+1].i.extend(e[k+1]);
        }
        for(auto it=h.rbegin();it!=h.rend();++it){
            r.total=r.total+full[1].m*(emission(1,*it)*(1-e[1]));
            for(int k=1;k<=n;k++){
                W f{},g{};
                if(k<n){
                    W base=full[k+1].m*emission(k+1,*it);
                    f=base*(1-a[k+1]-b[k+1]);
                    g=base*(1-e[k+1]);
                }
                r.m[k-1]=f+full[k].d*b[k];
                r.i[k-1]=g;
                r.d[k-1]=g+full[k].d.extend(e[k]);
            }
            for(int k=n-1;k>=1;k--){
                W v=full[k+1].i;
                full[k]={r.m[k-1]+v*a[k+1],r.i[k-1]+v.extend(e[k+1]),r.d[k-1]};
            }
        }
        return r;
    }
};
template<class T> T take(istream& in){
    T v;
    if(!in.read((char*)&v,sizeof v)) throw runtime_error("short output");
    return v;
}
int main(int argc,char** argv)try{
    ifstream in(argv[1]),out(argv[2],ios::binary);
    int R,H;
    while(in>>R>>H){
        vector<Read> reads(R);
        for(auto& r:reads)r.load(in);
        vector<string> h(H),parts[2];
        long long skew=0;
        for(string& s:h){
            in>>s;
            int c=take<int>(out);
            if(c<=0||c>=int(s.size()))throw runtime_error("illegal cut");
            skew+=abs(2*c-int(s.size()));
            for(int d:{0,1}){
                string p=d?s.substr(c):s.substr(0,c);
                auto& list=parts[d];
                if(find(list.begin(),list.end(),p)==list.end())list.push_back(p);
            }
        }
        double err[4]={};
        auto test=[&](int d,double v,double ref,double tol){
            if(!isfinite(v)||!isfinite(ref)||(d!=2&&v<0))err[d]=1e100;
            else err[d]=max(err[d],min(1e100,abs(v-ref)/tol));
        };
        long long T=0,N=0,L[2]={},idle=0;
        for(auto& r:reads)T+=r.seq.size();
        for(auto& s:h)N+=s.size();
        for(int d:{0,1}){
            vector<int> lens;
            for(auto& s:parts[d]){L[d]+=s.size();lens.push_back(s.size());}
            sort(lens.rbegin(),lens.rend());
            for(int i=0;i<int(lens.size());i++)idle+=lens[i-i%4]-lens[i];
            for(auto& r:reads)for(auto& s:parts[d]){
                auto got=take<Record>(out), ref=d?r.reverse(s):r.forward(s);
                auto check=[&](W v,W x){
                    test(d,v.p,x.p,1e-250+1e-7*abs(x.p));
                    test(d,v.c,x.c,1e-250+1e-7*abs(x.c));
                };
                check(got.total,ref.total);
                for(int i=0;i<int(r.seq.size());i++){
                    check(got.m[i],ref.m[i]);check(got.i[i],ref.i[i]);check(got.d[i],ref.d[i]);
                }
            }
        }
        for(auto& r:reads)for(auto& s:h){
            W z=r.forward(s).total;
            test(2,take<double>(out),log10(z.p/s.size()),1e-7);
            test(3,take<double>(out),z.c/z.p,1e-7);
        }
        cout<<T*N<<' '<<T*L[0]<<' '<<T*L[1]<<' '<<R*(parts[0].size()+parts[1].size())
            <<' '<<2*R*H<<' '<<T*skew<<' '<<T*idle;
        for(double v:err)cout<<' '<<setprecision(17)<<v;
        cout<<endl;
    }
    if(out.peek()!=EOF)throw runtime_error("trailing output");
}catch(exception& e){cerr<<e.what()<<endl;return 1;}
