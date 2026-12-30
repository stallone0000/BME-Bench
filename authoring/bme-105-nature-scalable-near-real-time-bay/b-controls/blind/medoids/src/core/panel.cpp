#include "api.h"
#include <numeric>
#include <random>
namespace forest {
auto select_panel(const std::vector<Draw>& d,int B,int T,int F)->std::vector<int>{
 int D=d.size();
 double limits[5][5]={{0.000759, 0.000541, 0.017468, 0.000574, 0.014036}, {0.000957, 0.002049, 0.021503, 0.001009, 0.020951}, {0.000357, 0.00097, 0.009065, 0.000227, 0.013953}, {0.000473, 0.001058, 0.013263, 0.000138, 0.009677}, {0.000979, 0.002028, 0.025625, 0.00105, 0.051694}};
 auto L=limits[D>=224?4:(F-6)/2];
 Row w(D),mu(3*B);
 double peak=-INFINITY;
 for(auto& x:d)peak=std::max(peak,x.log_ratio);
 for(int i=0;i<D;i++)w[i]=exp(d[i].log_ratio-peak);
 double sum=std::accumulate(w.begin(),w.end(),0.);
 for(auto& x:w)x/=sum;
 using Mat=std::vector<Row>;
 Mat e(D,Row(3*B)), x[5];
 for(int i=0;i<D;i++)for(int b=0;b<B;b++)for(int h=0;h<3;h++){
   int a=h*T/3,z=(h+1)*T/3;
   for(int j=a;j<z;j++)e[i][3*b+h]+=d[i].joint[b*T+j]/(z-a);
   mu[3*b+h]+=w[i]*e[i][3*b+h];
 }
 for(int i=0;i<D;i++){
   Row a,p(T),v,c;
   for(int b=0;b<B;b++){
     if(b%2)for(int j=0;j<T;j++)p[j]+=d[i].joint[b*T+j];
     for(int h=3*b;h<3*b+3;h++){
       if(b%2)a.push_back(e[i][h]+e[i][h-3]);
       v.push_back(pow(e[i][h]-mu[h],2));
     }
     c.push_back(e[i][3*b+2]-e[i][3*b]);
   }
   x[0].push_back(a);x[1].push_back(p);x[2].push_back(v);x[3].push_back(c);
   Row cross; for(int b=0;b<B;b++)for(int q=0;q<B;q++)cross.push_back((e[i][3*b]-mu[3*b])*(e[i][3*q+2]-mu[3*q+2])); x[4].push_back(cross);
 }
 Mat K(D,Row(D)); std::vector<Mat> gram(5,K);
 for(int f=0;f<5;f++){
   auto& y=x[f];
   double var=0;
   for(int j=0;j<(int)y[0].size();j++){
     double avg=0;
     for(int i=0;i<D;i++)avg+=w[i]*y[i][j];
     for(int i=0;i<D;i++){y[i][j]-=avg;var+=w[i]*pow(y[i][j],2);}
   }
   for(int i=0;i<D;i++)for(int l=0;l<D;l++)
     K[i][l]+=gram[f][i][l]=std::inner_product(y[i].begin(),y[i].end(),y[l].begin(),0.)/(L[f]*std::max(var,1e-15));
 }
 // Greedy weighted facility location with locked medoids and PAM refinement.
 Mat dist(D,Row(D));
 for(int i=0;i<D;i++)for(int j=0;j<D;j++)
   dist[i][j]=std::max(0.,K[i][i]+K[j][j]-2*K[i][j]);
 std::vector<int> ids;
 std::vector<bool> used(D);
 for(int k:{F,2*F,4*F}){
   int locked=ids.size();
   auto replace=[&](int slot){
     Row closest(D,1e100);
     for(int pos=0;pos<(int)ids.size();pos++)if(pos!=slot)
       for(int j=0;j<D;j++)closest[j]=std::min(closest[j],dist[ids[pos]][j]);
     auto cost=[&](int a){
       double v=0;
       for(int j=0;j<D;j++) v+=w[j]*std::min(closest[j],dist[a][j]);
       return v;
     };
     int best=ids[slot];
     double low=best<0?1e100:cost(best);
     for(int a=0;a<D;a++)if(!used[a]){
       double value=cost(a);
       if(value<low){best=a;low=value;}
     }
     if(best==ids[slot])return false;
     if(ids[slot]>=0)used[ids[slot]]=false;
     used[ids[slot]=best]=true;
     return true;
   };
   while((int)ids.size()<k){ids.push_back(-1);replace(ids.size()-1);}
   for(int iter=0;iter<30;iter++){
     bool changed=false;
     for(int i=locked;i<k;i++) changed|=replace(i);
     if(!changed)break;
   }
   Row mass(k,1);
   for(int it=0;it<400;it++){
     double gain=0;
     for(int i=0;i<k;i++)for(int j=0;j<i;j++){
       int a=ids[i],b=ids[j];
       double slope=0;
       for(int l=0;l<k;l++)slope+=mass[l]*(K[a][ids[l]]-K[b][ids[l]]);
       double shift=std::clamp(-slope/std::max(1e-15,dist[a][b]),
          std::max(.1-mass[i],mass[j]-3),std::min(3-mass[i],mass[j]-.1));
       gain-=shift*(2*slope+shift*dist[a][b]);
       mass[i]+=shift;
       mass[j]-=shift;
     }
     if(gain<1e-10)break;
   }
   for(auto z:mass)display_weights.push_back(z/k);
 }
 return ids;
}
}
