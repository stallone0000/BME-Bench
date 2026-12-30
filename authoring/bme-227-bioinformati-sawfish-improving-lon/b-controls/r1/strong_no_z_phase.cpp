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

// A local word is ordered newest bit first. Condition jointly on the
// endpoint tag and the DNA, with distinct capture denominators for splits.
struct Site {
  array<array<Pair,64>,4> obs{};
  array<double,4> flip;
  Table jump{};
  bool span=false;
};
vector<Site> factors(int n,const vector<Fragment>& reads) {
  const auto& panel=reads.front().panel;
  vector<Site> L(n);
  for(int i=0;i<n;i++) {
    auto& interval=panel[i];
    L[i].jump.fill(1);
    for(int s=0;s<4;s++) {
      auto& d=interval.sample[s];
      double q=L[i].flip[s]=0.5;
      for(int z=0;z<16;z++) L[i].jump[z]*=bit(z,s)?q:1-q;
      for(int w=0;w<64;w++) for(int z=0;z<2;z++) {
        double c0=1+interval.change*bit(w,3), c1=1+interval.change*bit(w,0);
        double ll=0;
        for(int b=0;b<2;b++) {
          double l=(b^z)?interval.leakage:1-interval.leakage;
          double mu=.15+d.exposure*(l*c0+(1-l)*c1);
          ll+=d.count[b]*log(mu)-mu;
        }
        L[i].obs[s][w][z]=ll;
      }
    }
  }
  for(auto& f:reads) {
    int i=f.sites.back();
    L[i].span|=i-f.sites.front()==2;
    for(int a=0;a<8;a++) for(int b=0;b<8;b++) {
      double u=1,v=1,ra=1,rb=1,ind=1;
      Pair split{};
      for(size_t j=0;j<f.sites.size();j++) {
        int k=f.sites[j],x=bit(a,i-k),y=bit(b,i-k);
        double r=x?panel[k].retention:1, t=y?panel[k].retention:1;
        double p=f.evidence[j][x], q=f.evidence[j][y];
        u*=p; v*=q; ra*=r; rb*=t;
        if(k==i) split={ind*p*r/(r+t),ind*q*t/(r+t)};
        else ind*=(p*r+q*t)/(r+t);
      }
      Pair joint={(1-f.split)*u*ra/(ra+rb)+f.split*split[0],
                  (1-f.split)*v*rb/(ra+rb)+f.split*split[1]};
      for(int z=0;z<2;z++) {
        int h=f.tag^z;
        double likelihood=(1-f.tag_error)*joint[h]+f.tag_error*joint[1-h];
        L[i].obs[f.sample][8*a+b][z]+=log(max(1e-100,likelihood));
      }
    }
  }
  for(auto& l:L) for(auto& sample:l.obs) {
    double peak=-1e300;
    for(auto p:sample) peak=max({peak,p[0],p[1]});
    for(auto& p:sample) for(auto& v:p) v=exp(v-peak);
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

// The four independent tag frame changes act on the orientation index.
// Retain only two previous founder columns across cuts in the graph.
template<int S>
void mixBit(Table& w,double p) {
  constexpr int d=1<<S;
  for(int b=0;b<16;b+=2*d) for(int j=b;j<b+d;j++) {
    double x=w[j],y=w[j+d];
    w[j]=x*(1-p)+y*p;
    w[j+d]=y*(1-p)+x*p;
  }
}
using Layer=array<Table,256>;
struct Chain {
  int t;
  const vector<Site>* sites;
  vector<Layer> filter,predict;
  Weights last;
  double logmass=0;

  void fit(int transmission,const vector<double>& freq,const vector<Site>& L) {
    t=transmission;
    sites=&L;
    int n=L.size();
    filter.resize(n);
    predict.resize(n);
    for(int i=0;i<n;i++) {
      auto& site=L[i];
      auto& pre=predict[i];
      auto& cur=filter[i];
      int rows=i==0?1:i==1?16:256;
      if(!i) pre[0].fill(1./16);
      else for(int y=0;y<rows;y++) {
        auto& w=pre[y];
        w=filter[i-1][y];
        mixBit<0>(w,site.flip[0]);
        mixBit<1>(w,site.flip[1]);
        mixBit<2>(w,site.flip[2]);
        mixBit<3>(w,site.flip[3]);
      }
      if(!site.span && rows==256) {
        rows=16;
        for(int y=16;y<256;y++) for(int k=0;k<16;k++) pre[y%16][k]+=pre[y][k];
      }
      Table priorX;
      for(int x=0;x<16;x++) priorX[x]=prior(freq[i],x);
      for(int w=0;w<rows*16;w++) {
        const auto& ix=index3[t][w];
        const auto& a=site.obs[0][ix[0]];
        const auto& b=site.obs[1][ix[1]];
        const auto& c=site.obs[2][ix[2]];
        const auto& d=site.obs[3][ix[3]];
        auto& f=cur[w%256];
        auto& g=pre[w>>4];
        double p=priorX[w%16];
        double par[4]={p*a[0]*b[0],p*a[1]*b[0],p*a[0]*b[1],p*a[1]*b[1]};
        for(int j=0;j<4;j++) {
          double child=c[j%2]*d[j/2];
          for(int k=0;k<4;k++) f[j*4+k]+=g[j*4+k]*(par[k]*child);
        }
      }
      double total=0;
      for(auto& row:cur) total+=accumulate(row.begin(),row.end(),0.);
      if(!(total>0)) {logmass=-INFINITY;return;}
      logmass+=log(total);
      for(auto& row:cur) for(auto& x:row) x*=1./total;
    }
    double sum=0;
    for(int k=0;k<4096;k++) last[k]=sum+=filter.back()[k/16][k%16];
  }

  vector<int> draw(mt19937& rng) const {
    auto uniform=[&]{return (rng()+.5)/4294967296.;};
    auto pick=[&](const Table& p){
      double r=uniform()*accumulate(p.begin(),p.end(),0.);
      for(int j=0;j<15;j++) if((r-=p[j])<0) return j;
      return 15;
    };
    int n=filter.size();
    vector<int> path(n);
    int state=lower_bound(last.begin(),last.end(),uniform()*last.back())-last.begin();
    int z=state%16, pair=state/16;
    path[n-1]=pair%16;
    path[n-2]=pair/16;
    for(int i=n-1;i>=2;i--) {
      auto& site=(*sites)[i];
      Table p;
      for(int x=0;x<16;x++) {
        int prev=16*x+pair/16;
        if(site.span) {
          auto& ix=index3[t][256*x+pair];
          double v=predict[i][prev][z];
          for(int s=0;s<4;s++) v*=site.obs[s][ix[s]][bit(z,s)];
          p[x]=v;
        } else {
          p[x]=0;
          for(int j=0;j<16;j++) p[x]+=filter[i-1][prev][j]*site.jump[z^j];
        }
      }
      path[i-2]=pick(p);
      pair=16*path[i-2]+pair/16;
      for(int j=0;j<16;j++) p[j]=filter[i-1][pair][j]*site.jump[z^j];
      z=pick(p);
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
