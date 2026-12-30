#include <iostream>
#include <iomanip>
int main(){
 int d,n,g,t,m,f;
 std::cin>>d>>n>>g>>t>>m>>f;
 std::cout<<std::setprecision(17);
 for(int i=0;i<d;i++){
   std::cout<<0;
   for(int b=0;b<2*g+2;b++)for(int j=0;j<t;j++)std::cout<<" "<<1./(2*g+2);
   std::cout<<"\n";
 }
 for(int i=0;i<4*f;i++)std::cout<<i<<" ";
 std::cout<<"\n";
 for(int k:{f,2*f,4*f})for(int i=0;i<k;i++)std::cout<<1./k<<" ";
 std::cout<<"\n";
}
