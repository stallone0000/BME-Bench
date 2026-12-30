#include "panel.hpp"
#include <iostream>
#include <fstream>
#include <map>
#include <set>
#include <algorithm>
#include <iomanip>
using Real=long double;
void require(bool ok,const char* msg){
    if(!ok) throw runtime_error(msg);
}
struct Model {
    int n,L;
    double emission[153][145], gap[17];
    Model(const Library& l,int h,const Read& r,const string& s):n(r.bases.size()),L(s.size()){
        for(int i=0;i<n;i++){
            double e=pow(10.,-(r.qual[i]-33)/10.);
            char y=r.bases[i];
            auto B=[&](char b){return y==b?1-e:e/3;};
            for(int j=max(0,i-8);j<min(L,i+9);j++)
                emission[i][j]=y=='N'?.25L:s[j]=='C'?
                    (1-l.conv[h])*B('C')+l.conv[h]*B('T'):B(s[j]);
        }
        for(int k=1;k<=16;k++)
            gap[k]=l.open[h]*max(pow(.21,k-1),.04*pow(.73,k-1));
    }
    // DP nodes end in M. Each incoming arc has zero or one complete run.
    Real total()const{
        double dp[153][145]={};
        dp[1][1]=emission[0][0];
        for(int i=2;i<=n;i++) for(int j=max(2,i-8);j<=min(L,i+8);j++){
            double v=dp[i-1][j-1],ins=1;
            for(int k=1;k<=min(i-2,8+i-j);k++){
                ins*=.25;
                v+=dp[i-1-k][j-1]*gap[k]*ins;
            }
            for(int k=1;k<=min(j-2,8+j-i);k++)
                v+=dp[i-1][j-1-k]*gap[k];
            dp[i][j]=v*emission[i-1][j-1];
        }
        return dp[n][L];
    }
    Real path(const string& s)const{
        require(s.size()>=2 && s.size()<=size_t(n+L) && s.front()=='M' && s.back()=='M',"endpoints");
        int i=0,j=0,k=0;
        Real w=1;
        char last='M';
        for(char c:s){
            if(c=='M'){
                require(i<n && j<L,"overrun");
                w*=emission[i++][j++];
                k=0;
            }else{
                require((c=='D'||c=='I') && (last=='M'||last==c),"gap");
                if(c=='I') ++i,w*=.25;
                else ++j;
                require(abs(i-j)<=8 && i<=n && j<=L,"band");
                ++k;
                w*=gap[k]/(k==1?1:gap[k-1]);
            }
            last=c;
        }
        require(i==n && j==L,"length");
        return w;
    }
};
int main(int argc,char** argv){
    ifstream ans(argv[1]);
    Batch b;
    int count=0;
    Real J=0,M=0,A=0,U=0,T=0,V=0;
    try{
        while(load_batch(b)){
            auto& l=b.panel.lib;
            for(size_t i=0;i<b.reads.size();i++){
                auto& hits=b.candidates[i];
                require(!hits.empty(),"fixture missing hit");
                int a;
                require(bool(ans>>a)&&a>=1&&a<=64,"count");
                vector<array<string,2>> paths(a);
                vector<int> ids(a);
                set<pair<int,array<string,2>>> unique;
                for(int t=0;t<a;t++){
                    require(bool(ans>>ids[t]>>paths[t][0]>>paths[t][1]),"truncated");
                    require(any_of(hits.begin(),hits.end(),[&](auto& x){return x.id==ids[t];}),"locus");
                    require(unique.emplace(ids[t],paths[t]).second,"duplicate");
                }
                // Each entry holds the full mass and the retained mass.
                map<int,array<Real,2>> locus;
                map<tuple<int,int,string>,array<Real,2>> row;
                Real z=0,joint=0,marg=0;
                for(auto& x:hits) for(int h=0;h<2;h++){
                    Model left(l,h,b.reads[i].end[0],x.ref[0]),right(l,h,b.reads[i].end[1],x.ref[1]);
                    Real f=x.prior*(h?l.mix:1-l.mix),u=left.total(),v=right.total();
                    z+=f*u*v;
                    locus[x.id][0]+=f*u*v;
                    set<string> used[2];
                    for(int t=0;t<a;t++) if(ids[t]==x.id){
                        Real r=left.path(paths[t][0]),s=right.path(paths[t][1]);
                        joint+=f*r*s;
                        locus[x.id][1]+=f*r*s;
                        auto& first=row[{x.id,0,paths[t][0]}];
                        auto& second=row[{x.id,1,paths[t][1]}];
                        first[1]+=f*r*s;
                        second[1]+=f*r*s;
                        if(used[0].insert(paths[t][0]).second) marg+=f*r*v,first[0]+=f*r*v;
                        if(used[1].insert(paths[t][1]).second) marg+=f*s*u,second[0]+=f*s*u;
                    }
                    if(!h) U+=used[0].size()+used[1].size();
                }
                require(z>0 && joint<=z*1.000000001L && marg<=z*2.000000001L,"normalization");
                J+=1-joint/z; M+=1-marg/(2*z); A+=a;
                require(joint>0,"zero retained mass");
                // TV equals the sum of positive excesses. Missing rows
                // never have positive excess.
                auto excess=[&](const auto& table){
                    Real sum=0;
                    for(auto& e:table) sum+=max(0.L,e.second[1]/joint-e.second[0]/z);
                    return sum;
                };
                T+=excess(locus);
                V+=excess(row)/2;
                count++;
            }
            b=Batch{};
        }
        string extra;
        require(!(ans>>extra)&&count==960,"framing");
        cout<<setprecision(18)<<double(J/count)<<' '<<double(M/count)<<' '<<double(A/count)<<' '<<double(U/count)<<' '<<double(T/count)<<' '<<double(V/count)<<endl;
    }catch(exception& e){cerr<<count<<" "<<e.what()<<endl;return 1;}
    return 0;
}
