#include "panel.hpp"
#include <iostream>
#include <map>
#include <set>
#include <tuple>
#include <iomanip>
#include <algorithm>

void demand(bool b,const char* why){if(!b) throw runtime_error(why);}

// Collapse every legal gap and the M following it into a single transition.
struct Model {
    int n,m;
    double emit[153][145], gap[17], inv[17];
    Model(const Library& lib,int h,const Read& r,const string& ref):
        n(r.bases.size()),m(ref.size()){
        for(int k=1;k<=16;k++)
            inv[k]=ldexp(1.,-2*k), gap[k]=lib.open[h]*max(pow(.21,k-1),.04*pow(.73,k-1));
        for(int i=1;i<=n;i++){
            double e=pow(.1,(r.qual[i-1]-33)/10.);
            char y=r.bases[i-1];
            auto call=[&](char b){return y=='N'?.25:y==b?1-e:e/3;};
            for(int j=max(1,i-8);j<=min(m,i+8);j++){
                char b=ref[j-1];
                emit[i][j]=b=='C'?call(b)*(1-lib.conv[h])+call('T')*lib.conv[h]:call(b);
            }
        }
    }
    double sum() const {
        double dp[153][145]={};
        dp[1][1]=emit[1][1];
        for(int i=2;i<=n;i++) for(int j=max(i-8,2);j<=min(m,i+8);j++){
            double v=dp[i-1][j-1];
            for(int k=1;k<=min(i-2,8+i-j);++k)
                v+=dp[i-k-1][j-1]*gap[k]*inv[k];
            for(int k=1;k<=min(j-2,8+j-i);++k)
                v+=dp[i-1][j-k-1]*gap[k];
            dp[i][j]=v*emit[i][j];
        }
        return dp[n][m];
    }
    double score(const string& s) const {
        demand(!s.empty()&&s.front()=='M'&&s.back()=='M'&&s.size()<=size_t(n+m),"endpoints");
        double p=1;
        int i=0,j=0,k=0;
        char prev='M';
        for(char c:s){
            demand(c=='M'||c=='I'||c=='D',"alphabet");
            i+=c!='D'; j+=c!='I';
            demand(abs(i-j)<=8&&i<=n&&j<=m,"bounds");
            if(c=='M'){
                if(k) p*=gap[k];
                k=0; p*=emit[i][j];
            }else{
                demand(prev=='M'||prev==c,"opposite gaps");
                ++k;
                if(c=='I') p*=.25;
            }
            prev=c;
        }
        demand(i==n&&j==m,"consumption");
        return p;
    }
};

#include <fstream>
int main(int argc,char** argv){
    ifstream out(argv[1]);
    Batch b;
    int count=0;
    long double J=0,M=0,A=0,U=0;
    try{
        while(b=Batch{},load_batch(b)){
            const auto& l=b.panel.lib;
            for(size_t q=0;q<b.reads.size();q++){
                auto& hits=b.candidates[q];
                demand(!hits.empty(),"fixture has no hit");
                int k;
                demand((out>>k)&&k>=1&&k<=64,"list size");
                set<tuple<int,string,string>> pairs;
                map<pair<int,int>,map<string,Weights>> rows;
                map<int,array<Weights,2>> sums;
                long double z=0,joint=0,mate=0;
                int nr=0;
                for(int t=0;t<k;t++){
                    int f; string x,y;
                    demand(bool(out>>f>>x>>y),"truncated");
                    demand(pairs.emplace(f,x,y).second,"duplicate");
                    rows[{f,0}][x]; rows[{f,1}][y];
                }
                for(auto& loc:hits){
                    int f=loc.id;
                    for(int h=0;h<2;h++){
                        long double w=loc.prior*(h?l.mix:1-l.mix);
                        auto& totals=sums[f];
                        for(int d=0;d<2;d++){
                            Model m(l,h,b.reads[q].end[d],loc.ref[d]);
                            totals[d][h]=m.sum();
                            for(auto& r:rows[{f,d}]) r.second[h]=m.score(r.first);
                        }
                        z+=w*totals[0][h]*totals[1][h];
                        for(int d=0;d<2;d++) for(auto& r:rows[{f,d}]){
                            mate+=w*r.second[h]*totals[1-d][h];
                            nr+=h==0;
                        }
                        for(auto& [id,x,y]:pairs) if(id==f)
                            joint+=w*rows[{f,0}][x][h]*rows[{f,1}][y][h];
                    }
                }
                for(auto& p:pairs) demand(sums.count(get<0>(p)),"ineligible");
                demand(z>0&&joint<=z*(1+1e-10)&&mate<=z*(2+1e-10),"normalization");
                J+=1-joint/z; M+=1-mate/(2*z); A+=k; U+=nr; ++count;
            }
        }
        string extra;
        demand(count==960&&!(out>>extra),"framing");
        cout<<setprecision(18)<<J/count<<" "<<M/count<<" "<<A/count<<" "<<U/count<<endl;
    }catch(exception& e){cerr<<count<<" "<<e.what()<<endl; return 1;}
}
