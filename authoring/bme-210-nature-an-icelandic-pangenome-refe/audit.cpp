#include "kernel.hpp"
#include <algorithm>
#include <cmath>
#include <cassert>
#include <iostream>
#include <numeric>
using namespace panel;

// Tiny direct enumeration independent of the reference's marginalization.
int main(){
    Family f{2,2,{.3,.7,.6,.4},{0,0,1,1,2,2},
        {{.1,.6,.2,.1},{.8,.05,.1,.05},{.25,.15,.1,.5},{.1,.1,.7,.1},
         {.3,.25,.2,.25},{.1,.35,.5,.05}}};
    auto actual=resolve(f);
    Matrix copy(4,Row(4)),origin(6,Row(4));
    double z=0;
    for(int mask=0;mask<256;mask++){
        double p=1;
        int x[4][2];
        for(int c=0;c<4;c++)for(int l=0;l<2;l++){
            x[c][l]=2*l+((mask>>(c*2+l))&1);
            p*=f.frequency[x[c][l]];
        }
        Matrix r(6,Row(4));
        for(int j=0;j<6;j++){
            int s=f.member[j];
            for(int l=0;l<2;l++)for(int c:{s==1?2:0,s==0?1:(s==1?3:2)})
                r[j][x[c][l]]+=f.evidence[j][x[c][l]];
            double w=std::accumulate(r[j].begin(),r[j].end(),0.);
            p*=w;
            for(auto& a:r[j]) a/=w;
        }
        z+=p;
        for(int c=0;c<4;c++)for(int l=0;l<2;l++)copy[c][x[c][l]]+=p;
        for(int j=0;j<6;j++)for(int k=0;k<4;k++)origin[j][k]+=p*r[j][k];
    }
    for(int c=0;c<4;c++)for(int k=0;k<4;k++)
        assert(std::abs(copy[c][k]/z-actual.copies[c][k])<1e-9);
    for(int j=0;j<6;j++)for(int k=0;k<4;k++)
        assert(std::abs(.99999*origin[j][k]/z+.00001/4-actual.origin[j][k])<1e-9);
    End a{std::string(60,'A'),std::string(60,'I')};
    std::string alt=a.bases; alt[0]='G';
    Window w1{0,0,a.bases},w2{90,90,a.bases},wrong{0,0,alt};
    auto score=extend({150,15,0},a,a,{{w1,w2,150},{wrong,w2,150}});
    assert(score[0]>score[1]+9);
    std::cout<<"256-state direct posterior agrees within 1e-9. Boundary mismatch check passed.\n";
}
