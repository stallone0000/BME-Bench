#include "spoa/graph.hpp"
#include "common.inc"
}
using namespace spoa;
int main() {
  vector<double> f{.2,.44,.35};
  vector<Fragment> reads{
    {0,.20,{0,1,2},{{.9,.1},{.34,.66},{.95,.05}}},
    {2,.05,{0,2},{{.32,.68},{.8,.2}}},
    {1,.30,{1},{{.43,.57}}},
    {3,.09,{0,1},{{.85,.15},{.13,.87}}}
  };
  for(int t=0;t<4;t++){
    Chain ch;
    ch.fit(t,f,factors(3,reads));
    double sum=0;
    for(int a=0;a<8;a++) for(int b=0;b<8;b++)
    for(int c=0;c<8;c++) for(int d=0;d<8;d++) {
      int chrom[4][2]={{a,b},{c,d},{a,c},{t%2?b:a,t>=2?d:c}};
      double w=1;
      for(int h:{a,b,c,d}) for(int i=0;i<3;i++) w*=h&(1<<i)?f[i]:1-f[i];
      for(auto& r:reads){
        double regular=0,split=0;
        for(int mask=0;mask<(1<<r.sites.size());mask++) {
          double l=1;
          for(int j=0;j<(int)r.sites.size();j++) {
            int x=chrom[r.sample][(mask>>j)&1];
            l*=r.evidence[j][(x>>r.sites[j])&1];
          }
          split+=l/(1<<r.sites.size());
          if(!mask||mask+1==(1<<r.sites.size())) regular+=l*.5;
        }
        w*=regular*(1-r.split)+split*r.split;
      }
      sum+=w;
    }
    cout << t << " absolute log evidence difference " << abs(log(sum)-ch.logmass) << endl;
    if(abs(log(sum)-ch.logmass)>1e-10) return 1;
  }
}
