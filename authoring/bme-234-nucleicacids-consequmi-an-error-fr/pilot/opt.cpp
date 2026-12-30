#include <algorithm>
#include <vector>
#include <random>
#include <numeric>
#include <cmath>
using namespace std;
struct Move{int u,v;double d; bool operator<(Move b)const{return d<b.d;}};
extern "C" void design(int n,int k,double*G,int*out,int mode,int rounds){
 mt19937 rng(17629);
 vector<int> idx(n); vector<double> a(n);
 auto gram=[=](int i,int j){return G[i*n+j];};
 auto change=[&](int u,int v){
   int i=idx[u],j=idx[v];
   for(int l=0;l<n;l++) a[l]+=2*(G[j*n+l]-G[i*n+l]);
   swap(idx[u],idx[v]);
 };
 double best=1e99;
 vector<Move> moves;
 iota(idx.begin(),idx.end(),0);
 for(int r=0;r<rounds;r++){
   if(r%4==0 || !mode){
     shuffle(idx.begin(),idx.end(),rng);
     fill(a.begin(),a.end(),0.);
     for(int i=0;i<k;i++){
       if(i>=r%9){
         auto cost=[&](int v){return a[v]+gram(v,v);};
         auto b=min_element(idx.begin()+i,idx.end(),[&](int u,int v){return cost(u)<cost(v);});
         iter_swap(idx.begin()+i,b);
       }
       for(int l=0;l<n;l++)a[l]+=2*gram(idx[i],l);
     }
   }else{
     for(int i=0;i<2+r%5;i++) change(rng()%k,k+rng()%(n-k));
   }
   while(true){
     Move m={0,0,-1e-10};
     for(int u=0;u<k;u++){
       int i=idx[u]; double c=gram(i,i)-a[i];
       for(int v=k;v<n;v++){
         int j=idx[v];
         double val=c+gram(j,j)+a[j]-2*gram(i,j);
         if(val<m.d)m={u,v,val};
       }
     }
     if(m.u==m.v){
       if(mode==0)break;
       moves.clear();
       for(int u=0;u<k;u++){
         int i=idx[u]; double c=gram(i,i)-a[i];
         for(int v=k;v<n;v++){
           int j=idx[v];moves.push_back({u,v,c+gram(j,j)+a[j]-2*gram(i,j)});
         }
       }
       int w=min(mode,(int)moves.size());
       if(w<(int)moves.size())nth_element(moves.begin(),moves.begin()+w,moves.end());
       Move p{};
       for(int l=0;l<w;l++){
         auto f=moves[l];int i=idx[f.u],j=idx[f.v];
         for(int b=0;b<l;b++){
           auto h=moves[b];if(h.u==f.u||h.v==f.v)continue;
           int ii=idx[h.u],jj=idx[h.v];
           double val=f.d+h.d+2*(gram(i,ii)+gram(j,jj)-gram(i,jj)-gram(j,ii));
           if(val<m.d){p=f;m={h.u,h.v,val};}
         }
       }
       if(m.u==m.v) break;
       change(p.u,p.v);
     }
     change(m.u,m.v);
   }
   double val=0;
   for(int i=0;i<k;i++)val+=a[idx[i]];
   if(val<best){best=val;copy_n(idx.begin(),k,out);}
 }
}
