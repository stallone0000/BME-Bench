#include "panel.hpp"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <map>
#include <set>
#include <tuple>
#include <stdexcept>
using Real=long double;
using Mass=array<Real,2>;
static void check(bool ok) {
    if(!ok) throw runtime_error("invalid alignment stream or panel");
}

// Independent forward sum over M-ending prefixes. Each gap is a whole run.
struct Measure {
    int n,m;
    double ins[17],del[17];
    vector<array<double,17>> emission;
    Measure(const Library& l,const Read& r,const string& t,int h):
        n(r.bases.size()),m(t.size()),emission(n) {
        double a=1,b=.04;
        for(int k=1;k<=16;k++,a*=.21,b*=.73) {
            del[k]=l.open[h]*max(a,b);
            ins[k]=ldexp(del[k],-2*k);
        }
        for(int i=0;i<n;i++) {
            double e=pow(10.,-(r.qual[i]-33)/10.);
            auto obs=[&](char c){ return r.bases[i]==c? 1-e : e/3; };
            for(int j=max(0,i-BAND);j<=min(m-1,i+BAND);j++) {
                double p=obs(t[j]);
                if(t[j]=='C') p=(1-l.conv[h])*p+l.conv[h]*obs('T');
                emission[i][j-i+BAND]=r.bases[i]=='N'? .25 : p;
            }
        }
    }
    Real sum() const {
        double f[160][17]{};
        for(int i=0;i<n;i++) for(int j=max(0,i-8);j<=min(m-1,i+8);j++) {
            int d=j-i+8;
            double v=(i && j)? f[i-1][d] : (i==0 && j==0);
            if(j>0) for(int k=1;k<i && d+k<=16;k++) v+=ins[k]*f[i-1-k][d+k];
            if(i>0) for(int k=1;k<j && k<=d;k++) v+=del[k]*f[i-1][d-k];
            f[i][d]=v*emission[i][d];
        }
        return f[n-1][m-n+8];
    }
    Real path(const string& p) const {
        check(!p.empty() && p.front()=='M' && p.back()=='M');
        int i=0,j=0;
        Real v=1;
        for(size_t a=0;a<p.size();) {
            char c=p[a++];
            if(c=='M') {
                check(i<n && j<m);
                v*=emission[i][j-i+8];
                ++i; ++j;
            } else {
                check(c=='I' || c=='D');
                int k=1;
                while(a<p.size() && p[a]==c) ++a,++k;
                check(k<=16 && a<p.size() && p[a]=='M');
                if(c=='D') j+=k,v*=del[k];
                else i+=k,v*=ins[k];
                check(abs(i-j)<=8);
            }
        }
        check(i==n && j==m);
        return v;
    }
};

int main(int argc,char** argv) try {
    check(argc==2);
    ifstream out(argv[1]);
    int count=0,supported=0;
    Real lost=0,miss=0,jobs=0,rows=0;
    for(;;) {
        Batch b;
        if(!load_batch(b)) break;
        const auto& l=b.panel.lib;
        for(size_t i=0;i<b.reads.size();i++) {
            int k=-1;
            check(bool(out>>k) && k>=1 && k<=64);
            const auto& loci=b.candidates[i];
            check(!loci.empty());
            ++count;
            supported+=loci.size();
            map<int,array<Mass,2>> sums;
            map<int,Mass> w;
            Real z=0;
            const auto& r=b.reads[i];
            for(auto& x:loci) {
                auto& s=sums[x.id];
                for(int h=0;h<2;h++) {
                    for(int j=0;j<2;j++) s[j][h]=Measure(l,r.end[j],x.ref[j],h).sum();
                    w[x.id][h]=x.prior*(h? l.mix : 1-l.mix);
                    z+=w[x.id][h]*s[0][h]*s[1][h];
                }
            }
            check(z>0);
            set<tuple<int,string,string>> seen;
            map<tuple<int,int,string>,Mass> cache;
            Real joint=0,single=0;
            for(int a=0;a<k;a++) {
                int id;
                string s[2];
                check(bool(out>>id>>s[0]>>s[1]) && seen.emplace(id,s[0],s[1]).second);
                auto it=find_if(loci.begin(),loci.end(),[&](auto& x){return x.id==id;});
                check(it!=loci.end());
                Mass v=w.at(id);
                for(int j=0;j<2;j++) {
                    auto [p,fresh]=cache.try_emplace({id,j,s[j]});
                    for(int h=0;h<2;h++) {
                        Real& q=p->second[h];
                        if(fresh) {
                            q=Measure(l,r.end[j],it->ref[j],h).path(s[j]);
                            single+=w[id][h]*q*sums[id][1-j][h];
                        }
                        v[h]*=q;
                    }
                }
                joint+=v[0]+v[1];
            }
            check(joint<=z*(1+1e-10L) && single<=2*z*(1+1e-10L));
            lost+=max(0.L,1-joint/z);
            miss+=max(0.L,1-single/(2*z));
            jobs+=k;
            rows+=cache.size();
        }
    }
    string rest;
    check(count && !(out>>rest));
    cout<<setprecision(14)<<double(lost/count)<<' '<<double(miss/count)<<' '
        <<double(jobs/count)<<' '<<double(rows/count)<<' '<<count<<' '<<supported<<'\n';
    return 0;
} catch(const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
