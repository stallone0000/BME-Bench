#include <algorithm>
#include <numeric>
#include <cmath>
#include <random>
#include <limits>

namespace spoa {
using namespace std;

// Sum over all single-gap placements, with separate left and right emission products.
double emission(const string& x,const string& y,const Noise& e) {
  int n=x.size(),m=y.size();
  if(abs(n-m)>1) return 0;
  auto base=[&](int i,int j){return x[i]==y[j]?1-e.substitution:e.substitution/3;};
  if(n==m) {
    double p=1-e.gap;
    for(int i=0;i<n;i++) p*=base(i,i);
    return p;
  }
  int l=min(n,m);
  vector<double> suffix(l+1,1);
  for(int i=l-1;i>=0;i--) suffix[i]=base(i+(n>m),i+(m>n))*suffix[i+1];
  double prefix=1,p=0;
  for(int i=0;i<=l;i++) {
    p+=prefix*suffix[i];
    if(i<l) prefix*=base(i,i);
  }
  return p*e.gap*.5/(l+1)/(m>n?4:1);
}

vector<Pair> Graph::Evidence(const vector<Noise>& noise) {
  auto paths=GenerateMultipleSequenceAlignment();
  for(auto& s:paths) s.erase(remove(s.begin(),s.end(),'-'),s.end());
  vector<Pair> result;
  for(size_t r=0;r<noise.size();++r) {
    auto e=noise[r];
    auto likelihood=[&](const string& x) {
      if(e.anchor>0) return emission(x.substr(0,e.anchor),paths[r+2],e);
      if(e.anchor<0) return emission(x.substr(x.size()+e.anchor),paths[r+2],e);
      return emission(x,paths[r+2],e);
    };
    double a=likelihood(paths[0]), b=likelihood(paths[1]);
    double p=a+b>0?a/(a+b):.5;
    p=e.alias+p*(1-2*e.alias);
    result.push_back({p,1-p});
  }
  return result;
}

int hap(int t,int s,int side) {
  if(s<2) return 2*s+side;
  return 2*side+(s==3?((t>>side)&1):0);
}
int bit(int x,int h) { return (x>>h)&1; }
int gt(int t,int s,int x) {return bit(x,hap(t,s,0))+bit(x,hap(t,s,1));}

Calls blank(int n) {
  Calls c;
  c.paths.fill(string(n,'0'));
  c.genotype.resize(n*4);
  c.cis.assign(2*n*(n-1),.5);
  return c;
}
void report(Calls& c,int t,int i,int x) {
  c.paternal=t&1;
  c.maternal=t>>1;
  for(int h=0;h<4;h++) c.paths[h][i]='0'+bit(x,h);
}

using Quartet=array<int,4>;
using Table=array<double,16>;

// Cache a molecule likelihood by the two local haplotype words (up to 3 bits).
using Links=array<array<double,64>,4>;
vector<Links> factors(int n,const vector<Fragment>& reads) {
  vector<Links> L(n);
  for(auto& l:L) for(auto& w:l) w.fill(1);
  for(auto& f:reads) {
    int i=f.sites.back();
    for(int a=0;a<8;a++) for(int b=0;b<8;b++) {
      double u=1,v=1,mix=1;
      for(size_t j=0;j<f.sites.size();j++) {
        int d=i-f.sites[j];
        double p=f.evidence[j][bit(a,d)], q=f.evidence[j][bit(b,d)];
        u*=p; v*=q; mix*=.5*(p+q);
      }
      L[i][f.sample][8*a+b]*=(1-f.split)*.5*(u+v)+f.split*mix;
    }
  }
  return L;
}
double prior(double f,int x) {
  double v=1;
  for(int h=0;h<4;h++) v*=bit(x,h)?f:1-f;
  return v;
}
using Weights=array<double,4096>;
const auto index3=[]{
  array<array<array<int,4>,4096>,4> ix{};
  for(int t=0;t<4;t++) for(int z=0;z<4096;z++) {
    int word[4];
    for(int h=0;h<4;h++) word[h]=4*bit(z,h+8)+2*bit(z,h+4)+bit(z,h);
    for(int s=0;s<4;s++) ix[t][z][s]=8*word[hap(t,s,0)]+word[hap(t,s,1)];
  }
  return ix;
}();

struct Chain {
  vector<Weights> cdf;
  array<double,256> last{};
  double logmass=0;

  void fit(int t,const vector<double>& freq,const vector<Links>& L,
           const vector<Table>* restriction=nullptr) {
    last[0]=1;
    int n=freq.size();
    cdf.resize(n);
    for(int i=0;i<n;i++) {
      Table p;
      for(int x=0;x<16;x++) p[x]=restriction?(*restriction)[i][x]:prior(freq[i],x);
      array<double,256> next{};
      for(int z=0;z<(i==0?16:i==1?256:4096);z++) {
        auto& idx=index3[t][z];
        double v=last[z>>4]*p[z&15];
        if(v>0) for(int s=0;s<4;s++) v*=L[i][s][idx[s]];
        cdf[i][z]=next[z&255]+=v;
      }
      double total=accumulate(next.begin(),next.end(),0.);
      logmass+=log(total);
      for(int y=0;y<256;y++) last[y]=next[y]/total;
    }
    partial_sum(last.begin(),last.end(),last.begin());
  }

  vector<int> draw(mt19937& rng) const {
    auto uniform=[&]{return (rng()+.5)/4294967296.;};
    int n=cdf.size();
    vector<int> path(n);
    int state=min(255,int(lower_bound(last.begin(),last.end(),uniform())-last.begin()));
    path[n-1]=state&15;
    path[n-2]=state>>4;
    for(int i=n-1;i>=2;i--) {
      auto& c=cdf[i];
      double cut=uniform()*c[state+3840];
      int x=0;
      while(x<15 && c[state+256*x]<cut) ++x;
      path[i-2]=x;
      state=(state>>4)+16*x;
    }
    return path;
  }
};

struct Draw {
  int t;
  vector<int> path;
};
void probabilities(Calls& c,const vector<Draw>& draws,bool dosage) {
  int n=c.paths[0].size();
  vector<int> hits(c.cis.size()),valid(c.cis.size());
  for(auto& d:draws) for(int s=0;s<4;s++) {
    int a=hap(d.t,s,0),b=hap(d.t,s,1);
    int k=s*n*(n-1)/2;
    for(int i=0;i<n;i++) {
      int x=d.path[i],g=bit(x,a)+bit(x,b);
      if(dosage) c.genotype[s*n+i][g]+=1./draws.size();
      if(g!=1) {k+=n-i-1;continue;}
      for(int j=i+1;j<n;j++,k++) {
        int y=d.path[j];
        if(bit(y,a)!=bit(y,b)) {
          valid[k]++;
          hits[k]+=bit(y,a)==bit(x,a);
        }
      }
    }
  }
  for(size_t k=0;k<c.cis.size();k++) c.cis[k]=(hits[k]+.5)/(valid[k]+1.);
}
// Minimize an empirical combination of unordered genotype errors and
// chromosome Hamming distance, respecting a single transmission per child.
Calls Graph::Resolve(const vector<double>& freq,const vector<Fragment>& reads) {
  int n=freq.size();
  auto c=blank(n);
  auto L=factors(n,reads);
  Chain chains[4];
  Table mass{};
  for(int t=0;t<4;t++) {
    chains[t].fit(t,freq,L);
    mass[t]=chains[t].logmass;
  }
  double peak=*max_element(mass.begin(),mass.begin()+4);
  for(int t=0;t<4;t++) mass[t]=exp(mass[t]-peak);
  mt19937 rng(92813);
  discrete_distribution<int> choose(mass.begin(),mass.begin()+4);
  vector<Draw> draws;
  for(int d=0;d<512;d++) {
    int t=choose(rng);
    draws.push_back({t,chains[t].draw(rng)});
  }
  probabilities(c,draws,true);
  double best=1e100;
  for(int t=0;t<4;t++) {
    if(mass[t]<.001) continue;
    vector<int> path=chains[t].draw(rng);
    for(int it=0;it<5;it++) {
      vector<array<Pair,4>> votes(n);
      for(int d=0;d<256;d++) for(int s=0;s<4;s++) {
        int a=hap(t,s,0),b=hap(t,s,1);
        int u=hap(draws[d].t,s,0),v=hap(draws[d].t,s,1);
        int corr=0;
        for(int i=0;i<n;i++) {
          int x=path[i],y=draws[d].path[i];
          corr+=(bit(x,a)-bit(x,b))*(bit(y,u)-bit(y,v));
        }
        if(corr<0) swap(u,v);
        for(int i=0;i<n;i++) {
          int y=draws[d].path[i];
          double l=bit(y,u),r=bit(y,v);
          if(!corr) l=r=.5*(l+r);
          votes[i][s][0]+=l/256;
          votes[i][s][1]+=r/256;
        }
      }
      double risk=0;
      bool changed=false;
      for(int i=0;i<n;i++) {
        double mn=1e30;
        int arg=0;
        for(int x=0;x<16;x++) {
          double cost=0;
          for(int s=0;s<4;s++) {
            cost+=1-c.genotype[s*n+i][gt(t,s,x)];
            for(int j=0;j<2;j++) cost+=.48*abs(bit(x,hap(t,s,j))-votes[i][s][j]);
          }
          if(cost<mn) mn=cost,arg=x;
        }
        risk+=mn;
        changed|=path[i]!=arg;
        path[i]=arg;
      }
      if(risk<best) {
        best=risk;
        for(int i=0;i<n;i++) report(c,t,i,path[i]);
      }
      if(!changed) break;
    }
  }
  return c;
}
}
