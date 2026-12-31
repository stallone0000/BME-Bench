#include "trainer.hpp"
#include <cmath>
#include <algorithm>
namespace assist {
Update OnlineTrainer::step(const Preview& next,const std::vector<Tick>& previous) {
    Update out;
    out.rank=8;
    int n=previous.size();
    for(int i=0;i<n;i++) {
        auto& s=previous[i];
        for(int l=0;l<2;l++) {
            auto em=s.state+16+l*4;
            double need=s.motor[l]+std::clamp((em[0]-em[1]+em[2]-em[3])/20.,-5.,5.);
            for(int h=1;h<=2;h++) {
                double phase=6.283185307*h*(i+6)/n;
                int j=4*(h-1)+2*l;
                out.gains[j]+=1.45*need*sin(phase)/n;
                out.gains[j+1]+=1.45*need*cos(phase)/n;
            }
        }
    }
    double ss=0;
    for(float g:out.gains) ss+=g*g;
    if(ss>49) for(float& g:out.gains) g*=7/sqrt(ss);
    return out;
}
}
