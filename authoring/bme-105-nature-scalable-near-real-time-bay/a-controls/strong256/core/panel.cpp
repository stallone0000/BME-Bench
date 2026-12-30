#include "api.h"
#include <numeric>
#include <random>
namespace forest {
auto select_panel(const std::vector<Draw>& d,int B,int T,int F)->std::vector<int>{
 int D=d.size();
 double limits[5][5]={{0.0137, 0.0262, 0.0443, 0.0209, 0.2028}, {0.0153, 0.0187, 0.0687, 0.0196, 0.1912}, {0.0135, 0.0093, 0.0432, 0.0122, 0.1209}, {0.0159, 0.014, 0.0851, 0.0184, 0.1838}, {0.0244, 0.0177, 0.0902, 0.0307, 0.212}};
 auto L=limits[D>=224 ? 4 : (F-6)/2];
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
 std::mt19937 rng(571);
 double best=INFINITY;
 std::vector<int> answer,order(D);
 std::iota(order.begin(),order.end(),0);
 for(int rep=0;rep<256;rep++){
   std::shuffle(order.begin(),order.end(),rng);
   Row dot(D);
   for(int i=0;i<4*F;i++){
     int pick=i;
     for(int j=i+1;j<D;j++){
       int a=order[pick],b=order[j];
       if((i>rep%5 || rep==0)&&2*dot[b]+K[b][b]<2*dot[a]+K[a][a])pick=j;
     }
     std::swap(order[i],order[pick]);
     for(int j=0;j<D;j++)dot[j]+=K[order[i]][j];
   }
   std::vector<Mat> sums(5,Mat(3,Row(D)));
   Row loss(5);
   for(int f=0;f<5;f++)for(int h=0;h<3;h++){
     for(int i=0;i<(F<<h);i++)for(int j=0;j<D;j++)sums[f][h][j]+=gram[f][order[i]][j];
     for(int i=0;i<(F<<h);i++)loss[f]+=sums[f][h][order[i]]/(F<<h);
   }
   auto objective=[](const Row& loss){return std::inner_product(loss.begin(),loss.end(),loss.begin(),0.);};
   Row next(5),winner;
   for(;;){
     double low=objective(loss)-1e-10;
     int u=-1,v=-1;
     for(int i=0;i<4*F;i++)for(int j=i+1;j<D;j++){
       int a=order[i],b=order[j];
       for(int f=0;f<5;f++){
         auto& A=gram[f];
         next[f]=loss[f];
         for(int h=0;h<3;h++)if(i<(F<<h)&&j>=(F<<h))
           next[f]+=(2*(sums[f][h][b]-sums[f][h][a]-A[a][b])+A[a][a]+A[b][b])/(F<<h);
       }
       double val=objective(next);
       if(val<low)low=val,u=i,v=j,winner=next;
     }
     if(u<0)break;
     for(int f=0;f<5;f++)for(int h=0;h<3;h++)if(u<(F<<h)&&v>=(F<<h))
       for(int j=0;j<D;j++)sums[f][h][j]+=gram[f][order[v]][j]-gram[f][order[u]][j];
     std::swap(order[u],order[v]);
     loss=winner;
   }
   double val=objective(loss);
   if(val<best)best=val,answer=order;
 }
 answer.resize(4*F);
 return answer;
}
}
