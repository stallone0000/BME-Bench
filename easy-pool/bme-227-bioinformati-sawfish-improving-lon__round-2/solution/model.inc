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

// Zero denotes no tract yet. The remaining codes retain the course,
// parental origin and length of affected suffix in the current read window.
constexpr double curve[2][3]={{.68,.88,.97},{.03,.29,.92}};
int event(int e) { return (e-1)/3; }
int age(int e) { return e?(e-1)%3+1:0; }
int advance(int e) { return e+(age(e)<3); }

using Assay=array<array<Pair,64>,16>; // samples 0,1,3 and 13 states for sample 2
struct Site {
  Assay obs{};
  array<double,4> flip;
  Table jump{};
  Table priorX;
};
int channel(int s,int e=0){return s==2?3+e:s==3?2:s;}

vector<Site> factors(const vector<double>& freq,const vector<Fragment>& reads) {
  int n=freq.size();
  const auto& panel=reads.front().panel;
  vector<Site> L(n);
  for(int i=0;i<n;i++) {
    auto& interval=panel[i];
    auto& l=L[i];
    l.jump.fill(1);
    l.priorX.fill(1);
    for(int s=0;s<4;s++) {
      auto& d=interval.sample[s];
      double q=l.flip[s]=d.flip;
      for(int z=0;z<16;z++){
        l.jump[z]*=bit(z,s)?q:1-q;
        l.priorX[z]*=bit(z,s)?freq[i]:1-freq[i];
      }
      for(int e=0;e<=(s==2?12:0);e++) for(int x:{0,1,8,9}) for(int z=0;z<2;z++){
        double ll=0;
        for(int v=s==2?0:2;v<3;v++){
          double imbalance=e?(event(e)%2?-1:1)*curve[event(e)/2][v]:0;
          double a=(1+imbalance)*(1+interval.change*bit(x,3));
          double b=(1-imbalance)*(1+interval.change*bit(x,0));
          for(int bin=0;bin<2;bin++){
            double w=(bin^z)?interval.leakage:1-interval.leakage;
            double mu=.15+d.exposure*(w*a+(1-w)*b);
            int k=v==2?d.count[bin]:interval.earlier[v][bin];
            ll+=k*log(mu)-mu;
          }
        }
        for(int w=x;w<64;w+=2) if((w&9)==x) l.obs[channel(s,e)][w][z]=ll;
      }
    }
  }
  for(const auto& f:reads){
    int i=f.sites.back();
    auto& site=L[i];
    // Each three-bit word encodes one chromosome, newest allele first.
    double weight[8],signal[8];
    for(int a=0;a<8;a++){
      weight[a]=signal[a]=1;
      for(size_t j=0;j<f.sites.size();j++){
        int k=f.sites[j],x=bit(a,i-k);
        if(x) weight[a]*=panel[k].retention;
        signal[a]*=f.evidence[j][x];
      }
    }
    for(int e=0;e<=(f.sample==2?12:0);e++){
      int h=e?event(e)%2:0;
      double r=e?curve[event(e)/2][f.visit]:0;
      int mask=(1<<age(e))-1;
      auto& likelihood=site.obs[channel(f.sample,e)];
      for(int a=0;a<8;a++) for(int b=0;b<8;b++){
        // The recombinant slot can span the left boundary.
        int keep=h?b:a, other=h?a:b, recombinant=(other&~mask)|(keep&mask);
        double u=weight[keep],v=(1-r)*weight[other],w=r*weight[recombinant];
        double left=(u*signal[keep]+w*signal[recombinant])/(u+v+w);
        double right=v*signal[other]/(u+v+w);
        double split=1,p=0,q=0;
        for(size_t j=0;j<f.sites.size();j++){
          int k=f.sites[j],x=bit(keep,i-k),y=bit(other,i-k);
          double imbalance=i-k<age(e)?r:0;
          double l=(1+imbalance)*(x?panel[k].retention:1);
          double m=(1-imbalance)*(y?panel[k].retention:1);
          p=split*l*f.evidence[j][x]/(l+m);
          q=split*m*f.evidence[j][y]/(l+m);
          split=p+q;
        }
        left+=(p-left)*f.split;
        right+=(q-right)*f.split;
        for(int z=0;z<2;z++){
          double err=(f.tag^z)==h?f.tag_error:1-f.tag_error;
          likelihood[8*a+b][z]+=log(max(1e-60,(1-err)*left+err*right));
        }
      }
    }
  }
  // Preserve relative evidence between tract hypotheses.
  for(auto& l:L) for(int s=0;s<4;s++){
    int first=channel(s),end=first+(s==2?13:1);
    double peak=-INFINITY;
    for(int c=first;c<end;c++) for(auto p:l.obs[c]) peak=max({peak,p[0],p[1]});
    for(int c=first;c<end;c++) for(auto& p:l.obs[c]) for(auto& v:p) v=exp(max(-100.,v-peak));
  }
  return L;
}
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

struct Row {
  int t,e,w,head,next;
  Table f,pred;
  double mass;
};
struct Draw {
  int t;
  vector<int> path;
  int start,state;
};

// Sparse filtering. Keep full orientation distributions inside the retained
// rows, merging all onsets older than the maximum molecule span.
constexpr int width=320;
using Rows=vector<Row>;
Rows step(const Site& l,Rows& prev,int i,int n){
  int offset[4*13*16];
  fill(begin(offset),end(offset),-1);
  Rows out;
  out.reserve(min(4*13*256,int(prev.size())*48));
  double hazard=.8/(n-.8*i);
  for(int j=0;j<int(prev.size());j++){
    auto& r=prev[j];
    auto& pred=r.pred;
    pred=r.f;
    mixBit<0>(pred,l.flip[0]);mixBit<1>(pred,l.flip[1]);
    mixBit<2>(pred,l.flip[2]);mixBit<3>(pred,l.flip[3]);
    auto extend=[&](int e,double prob){
      int& off=offset[(13*r.t+e)*16+r.w%16];
      if(off<0){
        off=out.size();
        for(int x=0;x<16;x++) out.push_back({r.t,e,16*(r.w%16)+x,-1});
      }
      // All successors of a normal row have the same predecessor list.
      r.next=out[off].head;
      for(int x=0;x<16;x++){
        auto& row=out[off+x];
        row.head=j;
        const auto& ix=index3[r.t][16*r.w+x];
        auto a=l.obs[0][ix[0]],b=l.obs[1][ix[1]],c=l.obs[3+e][ix[2]],d=l.obs[2][ix[3]];
        double p=prob*l.priorX[x];
        double par[4]={p*a[0]*b[0],p*a[1]*b[0],p*a[0]*b[1],p*a[1]*b[1]};
        for(int k=0;k<4;k++){
          double child=c[k%2]*d[k/2];
          for(int z=0;z<4;z++) row.f[4*k+z]+=pred[4*k+z]*(par[z]*child);
        }
      }
    };
    if(r.e) extend(advance(r.e),1);
    else{
      extend(0,1-hazard);
      for(int h=0;h<4;h++) extend(1+3*h,hazard/4);
    }
  }
  double mx=0;
  for(auto& r:out) mx=max(mx,r.mass=accumulate(r.f.begin(),r.f.end(),0.));
  auto end=remove_if(out.begin(),out.end(),[&](auto& r){return r.mass<1e-7*mx;});
  if(end-out.begin()>width){
    nth_element(out.begin(),out.begin()+width,end,[](auto& a,auto& b){return a.mass>b.mass;});
    end=out.begin()+width;
  }
  Rows keep(out.begin(),end);
  for(auto& r:keep) for(auto& v:r.f) v/=mx;
  return keep;
}

vector<Draw> sample(const vector<Site>& L,mt19937& rng){
  int n=L.size();
  vector<Rows> history(n+1);
  for(int t=0;t<4;t++){
    Row r{t,0,0}; r.f.fill(1./16);
    history[0].push_back(r);
  }
  for(int i=0;i<n;i++) history[i+1]=step(L[i],history[i],i,n);
  vector<double> weights;
  for(auto& r:history.back()) weights.push_back(r.mass);
  discrete_distribution<int> choice(weights.begin(),weights.end());
  auto pick=[&](const double* p,int n){
    double u=(rng()+.5)/4294967296.*accumulate(p,p+n,0.);
    for(int k=0;k<n-1;k++) if((u-=p[k])<0) return k;
    return n-1;
  };
  vector<Draw> draws;
  for(int iter=0;iter<512;iter++){
    auto* r=&history.back()[choice(rng)];
    int z=pick(r->f.data(),16);
    Draw d{r->t,vector<int>(n),n,r->e?event(r->e):0};
    for(int i=n-1;i>=0;i--){
      int x=d.path[i]=r->w%16;
      if(r->e) d.start=i;
      if(!i) break;
      // For a fixed destination row the event transition and site prior
      // are constant on the incoming edges. Only the read word varies.
      int ids[32],m=0;
      double p[32];
      auto& l=L[i];
      for(int j=r->head;j>=0;j=history[i][j].next){
        auto& a=history[i][j];
        const auto& ix=index3[d.t][16*a.w+x];
        double b=a.pred[z];
        for(int s=0;s<4;s++) b*=l.obs[channel(s,r->e)][ix[s]][bit(z,s)];
        ids[m]=j; p[m++]=b;
      }
      r=&history[i][ids[pick(p,m)]];
      for(int k=0;k<16;k++) p[k]=r->f[k]*l.jump[z^k];
      z=pick(p,16);
    }
    draws.push_back(move(d));
  }
  return draws;
}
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
