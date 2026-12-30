#include "types.hpp"
#include PLAN
int main(){
    Panel p;
    while(p.load(std::cin)){
        for(int c:partition(p.hap)) std::cout<<c<<" ";
        std::cout<<"\n";
    }
}
