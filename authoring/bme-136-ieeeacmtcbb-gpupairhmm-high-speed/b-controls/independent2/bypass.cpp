#include <iostream>
#include <string>
int main(int argc,char** argv){
 int r,h;
 std::string s;
 while(std::cin>>r>>h){
  for(int i=0;i<5*r;i++)std::cin>>s;
  while(h--){std::cin>>s;int c=s.size()/2;std::cout.write((char*)&c,4);}
 }
}
