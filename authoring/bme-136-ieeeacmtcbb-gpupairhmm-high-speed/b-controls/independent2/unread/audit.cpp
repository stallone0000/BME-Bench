#include "types.hpp"
using namespace std;
using W=Weight;
W operator+(W a,W b){return {a.p+b.p,a.count+b.count};}
W operator*(W a,double s){return {a.p*s,a.count*s};}
W ext(W a){return {a.p,a.p+a.count};}
struct Model {
 int m;
 double ins[129],del[129],gap[129],emit[129][90];
 Model(const Read&r):m(r.m){
  auto prob=[](int q){return pow(10.,-q/10.);};
  for(int i=1;i<=m;i++){
   int k=i-1;
   ins[i]=prob(r.ins[k]);del[i]=prob(r.del[k]);gap[i]=prob(r.gap[k]);
   double e=prob(r.q[k]);
   for(char c:string("ACGTN"))emit[i][int(c)]=(c=='N'||r.seq[k]=='N'||r.seq[k]==c)?1-e:e/3;
  }
 }
 struct Cell {W a,b,d;};
 Boundary forward(const string&s){
  Cell col[129]{};
  W total{};
  for(int c:s){
   Cell diag{{},{},{1,0}};
   for(int i=1;i<=m;i++){
    Cell old=col[i], up=col[i-1];
    col[i]={(diag.a*(1-ins[i]-del[i])+(diag.b+diag.d)*(1-gap[i]))*emit[i][c],
            up.a*ins[i]+ext(up.b)*gap[i],old.a*del[i]+ext(old.d)*gap[i]};
    diag=old;
   }
   total=total+col[m].a+col[m].b;
  }
  Boundary z{};
  z.total=total;
  for(int i=1;i<=m;i++){z.m[i-1]=col[i].a;z.i[i-1]=col[i].b;z.d[i-1]=col[i].d;}
  return z;
 }
 Boundary reverseDP(const string&s){
  Cell next[129]{},cur[129]{};
  Boundary z{};
  // At the far edge only stopping and vertical steps remain.
  for(int j=s.size();j>=0;j--){
   bool letter=j<int(s.size());
   for(int i=m;i>=1;i--){
    W a{},b{},d{};
    if(letter){
     W diag=i<m?next[i+1].a*emit[i+1][int(s[j])]:W{};
     if(i<m){
      a=diag*(1-ins[i+1]-del[i+1]);
      b=d=diag*(1-gap[i+1]);
     }
     a=a+next[i].d*del[i];
     d=d+ext(next[i].d)*gap[i];
    }
    if(!j){z.m[i-1]=a;z.i[i-1]=b;z.d[i-1]=d;}
    if(i==m)a=b=W{1,0};
    else {a=a+cur[i+1].b*ins[i+1];b=b+ext(cur[i+1].b)*gap[i+1];}
    cur[i]={a,b,d};
   }
   if(letter)z.total=z.total+next[1].a*(emit[1][int(s[j])]*(1-gap[1]));
   copy(cur+1,cur+m+1,next+1);
  }
  return z;
 }
};
ifstream bin;
template<class T>T getrec(){T x;bin.read((char*)&x,sizeof x);return x;}
int main(int argc,char**argv){
 bin.exceptions(ios::badbit|ios::failbit);
 bin.open(argv[1],ios::binary);
 Panel p;
 while(p.load(cin)){
  vector<string> f[2];vector<int> cuts;
  for(auto&s:p.hap){
   int c=getrec<int>();if(c<=0||c>=int(s.size()))return 2;
   cuts.push_back(c);
   for(int t:{0,1}){
    string a=t?s.substr(c):s.substr(0,c);
    if(find(f[t].begin(),f[t].end(),a)==f[t].end())f[t].push_back(a);
   }
  }
  double err[4]{};
  auto check=[&](double v,double ref,int k){
   double ratio=abs(v-ref)/(k<2?1e-250+abs(ref)*1e-7:1e-7);
   if(!isfinite(ratio)||(k!=2&&v<0))ratio=1e100;
   err[k]=max(err[k],ratio);
  };
  for(int t:{0,1})for(auto&r:p.reads){
   Model model(r);
   for(auto&s:f[t]){
    auto x=getrec<Boundary>(), y=t?model.reverseDP(s):model.forward(s);
    auto cmp=[&](W u,W v){check(u.p,v.p,t);check(u.count,v.count,t);};
    cmp(x.total,y.total);
    for(int i=0;i<r.m;i++){cmp(x.m[i],y.m[i]);cmp(x.i[i],y.i[i]);cmp(x.d[i],y.d[i]);}
   }
  }
  for(auto&r:p.reads){
   Model model(r);
   for(auto&s:p.hap){
    auto x=getrec<Answer>();auto y=model.forward(s).total;
    check(x.log10p,log10(y.p/s.size()),2);check(x.mean,y.count/y.p,3);
   }
  }
  for(double v:err)cout<<setprecision(17)<<v<<" ";
  for(int c:cuts)cout<<c<<" ";
  cout<<endl;
 }
 return bin.peek()!=EOF;
}
