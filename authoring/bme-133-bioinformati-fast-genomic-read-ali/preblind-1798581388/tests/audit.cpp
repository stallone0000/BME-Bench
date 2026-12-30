#include "panel.hpp"
#include <iostream>
#include <fstream>
#include <map>
#include <set>
#include <tuple>
#include <iomanip>
#include <algorithm>
using Real=long double;
using Sum=array<Real,2>;
struct Model {
    int n,m;
    double emit[153][145]{},gap[17]{},ins[17]{};
    Model(const Read& r,const string& ref,const Library& l,int h): n(r.bases.size()),m(ref.size()){
        for(int k=1;k<=16;k++){
            gap[k]=l.open[h]*max(pow(.21,k-1),.04*pow(.73,k-1));
            ins[k]=gap[k]*pow(.25,k);
        }
        for(int i=1;i<=n;i++){
            double e=pow(10.,-(r.qual[i-1]-33)/10.);
            auto b=[&](char x){return r.bases[i-1]=='N'?.25:r.bases[i-1]==x?1-e:e/3;};
            for(int j=max(1,i-8);j<=min(m,i+8);j++){
                char x=ref[j-1];
                emit[i][j]=x=='C'?(1-l.conv[h])*b(x)+l.conv[h]*b('T'):b(x);
            }
        }
    }
    Real total(){
        // Sum over previous match coordinates. A band crossing permits 16 gap bases.
        double d[153][145]{};
        d[0][0]=1;
        for(int i=1;i<=n;i++)for(int j=max(1,i-8);j<=min(m,i+8);j++){
            double s=d[i-1][j-1];
            for(int k=1;k<=min(i-2,8+i-j);k++)s+=ins[k]*d[i-1-k][j-1];
            for(int k=1;k<=min(j-2,8+j-i);k++)s+=gap[k]*d[i-1][j-1-k];
            d[i][j]=s*emit[i][j];
        }
        return d[n][m];
    }
    Real weight(const string& p){
        if(p.empty()||p.front()!='M'||p.back()!='M'||p.size()>n+m)throw 1;
        int i=0,j=0,k=0;
        Real w=1;
        char last='M';
        for(char c:p){
            if(c!='M'&&c!='I'&&c!='D')throw 1;
            i+=c!='D'; j+=c!='I';
            if(i>n||j>m||abs(i-j)>8)throw 1;
            if(c=='M'){
                if(k)w*=last=='I'?ins[k]:gap[k];
                w*=emit[i][j]; k=0;
            }else{
                if(k&&last!=c)throw 1;
                ++k;
            }
            last=c;
        }
        if(i!=n||j!=m)throw 1;
        return w;
    }
};
int main(int argc,char**argv){
    ifstream out(argv[1]);
    Real J=0,M=0;
    int A=0,U=0,N=0;
    try{
        Batch b;
        while(load_batch(b)){
            auto& l=b.panel.lib;
            for(int i=0;i<b.reads.size();i++){
                int count;
                if(!(out>>count)||count<1||count>64)throw 1;
                A+=count;
                set<tuple<int,string,string>> picks;
                map<int,array<map<string,Sum>,2>> rows;
                for(int k=0;k<count;k++){
                    int id;string a,c;
                    if(!(out>>id>>a>>c)||!picks.emplace(id,a,c).second)throw 1;
                    rows[id][0][a]; rows[id][1][c];
                }
                Real z=0,hits=0,marg=0;
                for(auto& x:b.candidates[i]){
                    auto& rr=rows[x.id];
                    Sum t[2];
                    for(int e=0;e<2;e++){
                        U+=rr[e].size();
                        for(int h=0;h<2;h++){
                            Model model(b.reads[i].end[e],x.ref[e],l,h);
                            t[e][h]=model.total();
                            for(auto& [p,v]:rr[e])v[h]=model.weight(p);
                        }
                    }
                    for(int h=0;h<2;h++){
                        Real f=x.prior*(h?l.mix:1-l.mix);
                        z+=f*t[0][h]*t[1][h];
                        for(int e=0;e<2;e++)for(auto& [p,v]:rr[e])marg+=f*v[h]*t[1-e][h];
                        for(auto& [id,a,c]:picks)if(id==x.id)hits+=f*rr[0].at(a)[h]*rr[1].at(c)[h];
                    }
                    rows.erase(x.id);
                }
                if(!rows.empty()||!(z>0))throw 1;
                J+=1-hits/z; M+=1-marg/(2*z); ++N;
            }
            b=Batch{};
        }
        string extra;
        if(out>>extra||N!=960)throw 1;
        cout<<setprecision(17)<<double(J/N)<<" "<<double(M/N)<<" "<<A<<" "<<U<<endl;
    }catch(...){cerr<<"invalid at pair "<<N+1<<endl;return 1;}
}
