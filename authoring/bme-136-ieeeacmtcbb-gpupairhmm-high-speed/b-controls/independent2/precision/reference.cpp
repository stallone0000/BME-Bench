#include <bits/stdc++.h>
using namespace std;
struct W {
    double p=0,c=0;
    void add(W x,double a=1,bool ext=false){
        p+=a*x.p;
        c+=a*(x.c+(ext?x.p:0));
    }
};
struct Record { W m[128],i[128],d[128],total; };
struct Cell { W m,i,d; };
struct Read {
    string seq;
    double q[129],a[129],b[129],e[129];
    int n;
    void load(ifstream& in){
        in>>seq;
        n=seq.size();
        for(auto ptr:{q,a,b,e}){
            string s; in>>s;
            for(int i=1;i<=n;i++) ptr[i]=pow(10.,(33-int(s[i-1]))/10.);
        }
    }
    double emit(int i,char h) const {
        char r=seq[i-1];
        return r==h||r=='N'||h=='N'?1-q[i]:q[i]/3;
    }
    Record evaluate(const string& s,bool reverse) const {
        Cell u[129]{},v[129]{};
        Cell *old=u,*cur=v;
        Record result{};
        for(int j=0;j<int(s.size());++j){
            fill(cur,cur+n+1,Cell{});
            if(!reverse){
                old[0].d={1,0};
                for(int i=1;i<=n;i++){
                    double t=emit(i,s[j]);
                    auto& x=cur[i];
                    x.m.add(old[i-1].m,t*(1-a[i]-b[i]));
                    x.m.add(old[i-1].i,t*(1-e[i]));
                    x.m.add(old[i-1].d,t*(1-e[i]));
                    x.d.add(old[i].m,b[i]);
                    x.d.add(old[i].d,e[i],true);
                    x.i.add(cur[i-1].m,a[i]);
                    x.i.add(cur[i-1].i,e[i],true);
                }
                result.total.add(cur[n].m);
                result.total.add(cur[n].i);
            } else {
                // Scatter the adjoints of this column to predecessor cells.
                old[n].m.add({1,0});
                old[n].i.add({1,0});
                for(int i=n;i>0;--i){
                    auto x=old[i];
                    double t=emit(i,s[s.size()-1-j]);
                    cur[i-1].m.add(x.m,t*(1-a[i]-b[i]));
                    cur[i-1].i.add(x.m,t*(1-e[i]));
                    cur[i-1].d.add(x.m,t*(1-e[i]));
                    cur[i].m.add(x.d,b[i]);
                    cur[i].d.add(x.d,e[i],true);
                    old[i-1].m.add(x.i,a[i]);
                    old[i-1].i.add(x.i,e[i],true);
                }
                result.total.add(cur[0].d);
            }
            swap(cur,old);
        }
        for(int i=0;i<n;i++){
            result.m[i]=old[i+1].m;
            result.i[i]=old[i+1].i;
            result.d[i]=old[i+1].d;
        }
        return result;
    }
};
ifstream datafile("out",ios::binary);
template<class T> T getval(){
    T x;
    if(!datafile.read((char*)&x,sizeof x)) throw runtime_error("truncated");
    return x;
}
double weight=0,answer=0;
bool ok(W x,W y){
    weight=max({weight,abs(x.p-y.p)/(1e-250+1e-7*y.p),abs(x.c-y.c)/(1e-250+1e-7*y.c)});
    return isfinite(x.p)&&isfinite(x.c)&&x.p>=0&&x.c>=0&&
        abs(x.p-y.p)<=1e-250+1e-7*y.p&&abs(x.c-y.c)<=1e-250+1e-7*y.c;
}
int main(){
    ifstream f("in");
    int r,h;
    while(f>>r>>h){
        vector<Read> reads(r);
        for(auto& x:reads)x.load(f);
        vector<string> hap(h),jobs[2];
        set<string> seen[2];
        for(auto& s:hap){
            f>>s;
            int c=getval<int>();
            if(c<=0||c>=int(s.size()))return 2;
            cout<<c<<' ';
            for(int side:{0,1}){
                string t=side?s.substr(c):s.substr(0,c);
                if(seen[side].insert(t).second)jobs[side].push_back(t);
            }
        }
        for(int side:{0,1}){
            int errors=0;
            for(auto& read:reads)for(auto& s:jobs[side]){
                auto x=getval<Record>(),y=read.evaluate(s,side);
                errors+=!ok(x.total,y.total);
                for(int i=0;i<read.n;i++)
                    errors+=!ok(x.m[i],y.m[i])+!ok(x.i[i],y.i[i])+!ok(x.d[i],y.d[i]);
            }
            cout<<errors<<' ';
        }
        int errors=0;
        for(auto& read:reads)for(auto& s:hap){
            auto x=getval<W>(),y=read.evaluate(s,false).total;
            answer=max({answer,abs(x.p-log10(y.p/s.size()))/1e-7,abs(x.c-y.c/y.p)/1e-7});
            errors+=!(isfinite(x.p)&&isfinite(x.c)&&x.c>=0&&y.p>0&&
                      abs(x.p-log10(y.p/s.size()))<=1e-7&&abs(x.c-y.c/y.p)<=1e-7);
        }
        cout<<errors<<'\n';
    }
    ofstream("/logs/verifier/errors")<<setprecision(17)<<weight<<" "<<answer<<endl;
    return datafile.peek()!=EOF;
}
