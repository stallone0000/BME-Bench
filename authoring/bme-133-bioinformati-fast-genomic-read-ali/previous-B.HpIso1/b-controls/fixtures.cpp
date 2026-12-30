#include "panel.hpp"
#include <iostream>
int main(){Batch b;int n=0,k=0;while(b=Batch{},load_batch(b))for(auto& h:b.candidates){if(h.empty())std::cerr<<"empty "<<n<<std::endl; k+=h.size();n++;}std::cout<<n<<" "<<k<<std::endl;}
