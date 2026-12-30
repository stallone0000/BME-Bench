#include "/workspace/src/graph.cpp"
using namespace spoa;
using namespace std;

// Sum the original capture, endpoint and depth laws directly. The test
// enumerates all 4096 founder triples for each transmission and integrates
// each individual's eight scaffold histories independently.
int main() {
  const vector<double> freq={.43,.57,.39};
  vector<Fragment> reads(8);
  auto& panel=reads[0].panel;
  panel.resize(3);
  for(int i=0;i<3;i++){
    panel[i].change=(i==1)?1:-1;
    panel[i].retention=i==1?1.85:.18;
    panel[i].leakage=.06;
    for(int s=0;s<4;s++) panel[i].sample[s]={1.8,i==0?0.:s==1?.5:.04,{s%3,(s+i)%4}};
  }
  mt19937 rng(199);
  for(bool bridge:{false,true}){
    for(int k=0;k<8;k++){
      auto& r=reads[k];
      r.sample=k%4; r.split=.12*k; r.tag=k%2; r.tag_error=.08;
      r.sites=k<4?vector<int>{0,1}:bridge?vector<int>{0,1,2}:vector<int>{1,2};
      r.evidence={{.19,.81},{.88,.12},{.53,.47}};
    }
    auto L=factors(3,reads);
    double offset=0;
    for(int t=0;t<4;t++){
      Chain model;
      model.fit(t,freq,L);
      Weights exact{};
      Table first{};
      int pair[4][2]={{0,1},{2,3},{0,2},{t%2,2+t/2}};
      for(int x=0;x<4096;x++){
        auto allele=[&](int i,int h){return (x>>(4*(2-i)+h))&1;};
        double prob=1;
        for(int i=0;i<3;i++) for(int h=0;h<4;h++) prob*=allele(i,h)?freq[i]:1-freq[i];
        Pair orient[4]{};
        for(int s=0;s<4;s++) for(int z=0;z<8;z++){
          double p=.5;
          for(int i=0;i<3;i++){
            auto d=panel[i].sample[s];
            if(i) p*=((z>>i)^(z>>(i-1)))&1?d.flip:1-d.flip;
            for(int b=0;b<2;b++){
              double mu=.15;
              for(int h=0;h<2;h++)
                mu+=d.exposure*(1+panel[i].change*allele(i,pair[s][h]))*
                  (h==(b^((z>>i)&1))?.94:.06);
              p*=pow(mu,d.count[b])*exp(-mu);
            }
          }
          for(auto& r:reads) if(r.sample==s){
            int k=r.sites.size();
            double den[2]{},num[2]{};
            for(int m=0;m<(1<<k);m++){
              int last=m>>(k-1);
              double w=1,lik=(last^((z>>r.sites.back())&1))==r.tag?.92:.08;
              for(int j=0;j<k;j++){
                int i=r.sites[j],b=allele(i,pair[s][(m>>j)&1]);
                if(b) w*=panel[i].retention;
                lik*=r.evidence[j][b];
              }
              den[1]+=w;num[1]+=w*lik;
              if(m==0||m+1==(1<<k)){den[0]+=w;num[0]+=w*lik;}
            }
            p*=(1-r.split)*num[0]/den[0]+r.split*num[1]/den[1];
          }
          orient[s][z>>2]+=p;
        }
        for(int z=0;z<16;z++){
          double w=prob;
          for(int s=0;s<4;s++) w*=orient[s][(z>>s)&1];
          exact[(x%256)*16+z]+=w;
          first[x>>8]+=w;
        }
      }
      double sum=accumulate(exact.begin(),exact.end(),0.),err=0;
      if(!t) offset=log(sum)-model.logmass;
      err=abs(log(sum)-model.logmass-offset);
      for(int k=0;k<4096;k++)
        err=max(err,abs(model.filter.back()[k/16][k%16]-exact[k]/sum));
      Table emp{};
      for(int d=0;d<100000;d++) emp[model.draw(rng)[0]]+=1e-5;
      double mc=0;
      for(int k=0;k<16;k++) mc=max(mc,abs(first[k]/sum-emp[k]));
      cout<<bridge<<" "<<t<<" max exact error "<<err<<" sample error "<<mc<<endl;
      if(!(err<1e-10 && mc<.01)) return 1;
    }
  }
}
