#include "/workspace/src/graph.cpp"
using namespace spoa;
using namespace std;

// Direct sum over 4^k split sources and the four physical nonsplit sources.
// Compare normalized terminal joint law after summing over founder triples,
// all 4 transmissions, 13 segment hypotheses and each sample's 8 label paths.
int main(){
  const vector<double> freq={.43,.57,.39};
  vector<Fragment> reads(12);
  auto& panel=reads[0].panel;
  panel.resize(3);
  for(int i=0;i<3;i++){
    panel[i].change=i==1?1:-1;
    panel[i].retention=i==1?1.85:.18;
    panel[i].leakage=.06;
    for(int s=0;s<4;s++) panel[i].sample[s]={1.8,i==0?0.:s==1?.5:.04,{s%3,(s+i)%4}};
    panel[i].earlier[0]={1,i};
    panel[i].earlier[1]={i+1,2};
  }
  for(int k=0;k<12;k++){
    auto& f=reads[k];
    f.sample=k%4; f.visit=f.sample==2?k/4:2; f.split=.08*k; f.tag=k%2; f.tag_error=.08;
    f.sites=k<4?vector<int>{0,1}:k<8?vector<int>{0,1,2}:vector<int>{0,2};
    f.evidence={{.19,.81},{.88,.12},{.53,.47}};
    f.evidence.resize(f.sites.size());
  }
  auto L=factors(freq,reads);
  Rows rows;
  for(int t=0;t<4;t++){
    Row r{t,0,0};r.f.fill(1./16);rows.push_back(r);
  }
  for(int i=0;i<3;i++) rows=step(L[i],rows,i,3);
  auto key=[](int t,int e,int w,int z){return ((t*13+e)*256+w)*16+z;};
  vector<double> ref(4*13*256*16), observed(ref.size());
  for(auto& r:rows) for(int z=0;z<16;z++) observed[key(r.t,r.e,r.w,z)]=r.f[z];
  constexpr double rho[2][3]={{.68,.88,.97},{.03,.29,.92}};
  // The per-sample enumerations depend on only two three-site paths.
  double cache[4][13][8][8][2]={};
  for(int s=0;s<4;s++) for(int e=0;e<13;e++)
    for(int a=0;a<8;a++)for(int b=0;b<8;b++)for(int z=0;z<8;z++){
      int K=e?2-(e-1)%3:3, R=e?((e-1)/3)%2:0, T=e?(e-1)/6:0;
      auto fraction=[&](int v){return e&&s==2?rho[T][v]:0.;};
      auto origin=[&](int slot,int site){return site>=K&&slot>=2?R:slot%2;};
      auto allele=[&](int h,int i){return ((h?b:a)>>i)&1;};
      double p=.5;
      for(int i=0;i<3;i++){
        auto d=panel[i].sample[s];
        if(i) p*=((z>>i)^(z>>(i-1)))&1?d.flip:1-d.flip;
        for(int v=s==2?0:2;v<3;v++)for(int bin=0;bin<2;bin++){
          double mu=.15;
          for(int slot=0;slot<4;slot++){
            int h=origin(slot,i);
            mu+=d.exposure*(slot>=2?fraction(v):1-fraction(v))*
              (1+panel[i].change*allele(h,i))*(h==(bin^((z>>i)&1))?.94:.06);
          }
          int k=v==2?d.count[bin]:panel[i].earlier[v][bin];
          p*=pow(mu,k)*exp(-mu);
        }
      }
      for(auto& f:reads) if(f.sample==s){
        double like=0;
        for(int split=0;split<2;split++){
          int k=f.sites.size();
          double den=0,num=0;
          for(int slots=0;slots<(split?1<<(2*k):4);slots++){
            double w=1,dna=1;
            for(int j=0;j<k;j++){
              int i=f.sites[j],slot=split?((slots>>(2*j))&3):slots;
              int h=origin(slot,i),x=allele(h,i);
              if(!j||split) w*=slot>=2?fraction(f.visit):1-fraction(f.visit);
              if(x) w*=panel[i].retention;
              dna*=f.evidence[j][x];
              if(j==k-1) dna*=((h^((z>>i)&1))==f.tag?.92:.08);
            }
            den+=w;num+=w*dna;
          }
          like+=(split?f.split:1-f.split)*num/den;
        }
        p*=like;
      }
      cache[s][e][a][b][z/4]+=p;
    }
  for(int t=0;t<4;t++)for(int e=0;e<13;e++)for(int code=0;code<4096;code++){
    int x[4]={};
    double mass=e?.8/12:.2;
    for(int h=0;h<4;h++)for(int i=0;i<3;i++){
      int bit=(code>>(4*(2-i)+h))&1;
      mass*=bit?freq[i]:1-freq[i];
      x[h]+=bit<<i;
    }
    int pair[4][2]={{0,1},{2,3},{0,2},{t%2,2+t/2}};
    for(int z=0;z<16;z++){
      double m=mass;
      for(int s=0;s<4;s++) m*=cache[s][e][x[pair[s][0]]][x[pair[s][1]]][(z>>s)&1];
      ref[key(t,e,code%256,z)]+=m;
    }
  }
  double a=accumulate(ref.begin(),ref.end(),0.),b=accumulate(observed.begin(),observed.end(),0.),l1=0;
  for(size_t j=0;j<ref.size();j++) l1+=abs(ref[j]/a-observed[j]/b);
  cout<<"unpruned normalized joint L1 "<<l1<<endl;
  return !(l1<1e-10);
}
