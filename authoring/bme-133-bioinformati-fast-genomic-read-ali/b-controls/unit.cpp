#define main hidden_main
#include "score.cpp"
#undef main
#include <cassert>
#include <functional>
int main(){
    End e;
    Library l{6,14,1,.31,{.01,.8},{.04,.002}};
    Read r{"CANTCTG","$KIH%GH"};
    for(int h=0;h<2;h++){
        Real z=e.partition(l,r,"CACCGA",h);
        Real sum=0;
        function<void(string,int,int)> visit=[&](string p,int i,int j){
            if(i==7 && j==6){if(p.back()=='M')sum+=e.weight(p);return;}
            if(i<7 && j<6)visit(p+"M",i+1,j+1);
            if(i<7 && p.back()!='D')visit(p+"I",i+1,j);
            if(j<6 && p.back()!='I')visit(p+"D",i,j+1);
        };
        visit("M",1,1);
        assert(fabsl(sum/z-1)<1e-12);
        for(string s:{"IMMMMMM","MMMMMMI","MIDMMMMIM","M2MMMMM","MMM","MMMMMMIIIM"}){
            bool rejected=false;
            try{e.weight(s);}catch(...){rejected=true;}
            assert(rejected);
        }
    }
}
