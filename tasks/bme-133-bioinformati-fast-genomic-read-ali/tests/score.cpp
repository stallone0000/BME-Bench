#include "panel.hpp"
#include <iostream>
#include <fstream>
#include <map>
#include <set>
#include <algorithm>
#include <iomanip>
using Real=long double;
using W=array<Real,2>;
void require(bool b){if(!b)throw runtime_error("invalid response");}

struct End {
    int n,m;
    double emit[153][145],gap[17],ins[17];
    Real partition(const Library& l,const Read& r,const string& s,int h){
        n=r.bases.size(); m=s.size();
        for(int d=1;d<=16;d++){
            gap[d]=l.open[h]*max(pow(.21,d-1),.04*pow(.73,d-1));
            ins[d]=ldexp(gap[d],-2*d);
        }
        // D[i][j] ends in M. Two consecutive matches enclose at most one run.
        double D[153][145]={};
        for(int i=1;i<=n;i++){
            double e=pow(10.,-(r.qual[i-1]-33)/10.);
            char y=r.bases[i-1];
            auto b=[&](char c){return y=='N'?.25:y==c?1-e:e/3;};
            for(int j=max(1,i-8);j<=min(m,i+8);j++){
                char c=s[j-1];
                emit[i][j]=c=='C'?(1.-l.conv[h])*b(c)+l.conv[h]*b('T'):b(c);
                double sum=(i==1 && j==1)?1:D[i-1][j-1];
                for(int d=1;d<=min(i-2,8+i-j);d++)sum+=D[i-1-d][j-1]*ins[d];
                for(int d=1;d<=min(j-2,8+j-i);d++)sum+=D[i-1][j-1-d]*gap[d];
                D[i][j]=sum*emit[i][j];
            }
        }
        return D[n][m];
    }
    Real weight(const string& s){
        require(!s.empty()&&s.front()=='M'&&s.back()=='M');
        int i=0,j=0;
        Real w=1;
        for(size_t a=0;a<s.size();){
            char c=s[a++];
            if(c=='M'){
                require(++i<=n&&++j<=m);
                w*=emit[i][j];
            }else{
                require(c=='I'||c=='D');
                int d=1;
                while(a<s.size()&&s[a]==c){a++;d++;}
                require(d<=16&&a<s.size()&&s[a]=='M');
                (c=='I'?i:j)+=d;
                require(abs(i-j)<=8);
                w*=c=='I'?ins[d]:gap[d];
            }
        }
        require(i==n&&j==m);
        return w;
    }
};
struct RowMass {W w; Real used=0;};
using Path=pair<string,string>;
int main(int argc,char**argv){
    ifstream out(argv[1]);
    int count=0;
    array<Real,6> costs{};
    try{
        for(;;){
            Batch b;
            if(!load_batch(b))break;
            auto& l=b.panel.lib;
            for(auto& pair:b.reads){
                auto& loc=b.candidates[count%24];
                if(loc.empty())throw runtime_error("empty index");
                count++;
                if(argc==3)continue;
                int a,id;
                require(bool(out>>a)&&a>=1&&a<=64);
                map<int,set<Path>> picks;
                for(int t=0;t<a;t++){
                    Path p;
                    require(bool(out>>id>>p.first>>p.second)&&picks[id].insert(p).second);
                }
                Real Z=0,H=0;
                vector<std::pair<Real,Real>> loci,rows;
                for(auto& x:loc){
                    auto& paths=picks[x.id];
                    map<string,RowMass> r[2];
                    for(auto& p:paths){r[0][p.first];r[1][p.second];}
                    W total[2];
                    for(int j=0;j<2;j++)for(int h=0;h<2;h++){
                        End e;
                        total[j][h]=e.partition(l,pair.end[j],x.ref[j],h);
                        for(auto& [s,v]:r[j])v.w[h]=e.weight(s);
                    }
                    auto joint=[&](W u,W v){return x.prior*((1.L-l.mix)*u[0]*v[0]+l.mix*u[1]*v[1]);};
                    Real z=joint(total[0],total[1]),q=0;
                    for(auto& [s,t]:paths){
                        auto& u=r[0][s]; auto& v=r[1][t];
                        Real w=joint(u.w,v.w);
                        u.used+=w;v.used+=w;q+=w;
                    }
                    loci.emplace_back(z,q); Z+=z; H+=q;
                    for(int j=0;j<2;j++)for(auto& [s,v]:r[j])
                        rows.emplace_back(joint(v.w,total[1-j]),v.used);
                    picks.erase(x.id);
                }
                require(picks.empty()&&H>0&&Z>0);
                // TV = sum of positive excesses on the conditioned support.
                costs[0]+=1-H/Z;costs[1]+=1;costs[2]+=a;costs[3]+=rows.size();
                for(auto [z,q]:loci)costs[4]+=max(0.L,q/H-z/Z);
                for(auto [z,q]:rows){
                    costs[1]-=z/(2*Z);
                    costs[5]+=max(0.L,q/H-z/Z)/2;
                }
            }
        }
        string extra;
        require(count==960&&!(out>>extra));
        for(auto v:costs)cout<<setprecision(18)<<v/count<<" ";
        cout<<endl;
    }catch(exception& e){cerr<<count<<" "<<e.what()<<endl;return 1;}
}
