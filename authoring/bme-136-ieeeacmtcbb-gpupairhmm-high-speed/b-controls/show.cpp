#include "types.hpp"
#include "plan.inc"
int main(){
    Panel p;
    for(int i=0;p.load(std::cin);i++)if(i==19){
        auto cuts=partition(p.hap);
        for(int j=0;j<int(cuts.size());j++)
            std::cout<<p.hap[j].size()<<" "<<cuts[j]<<" "<<p.hap[j].size()-cuts[j]<<"\n";
    }
}
