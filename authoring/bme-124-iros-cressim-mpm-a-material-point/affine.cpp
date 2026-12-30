#include "core/transfer.h"
#include <vector>
#include <iostream>
using namespace tissue;
int main(){
    for(float h:{1.f,1.18f,1.455f}){
        std::vector<float4> grid(16*16*16);
        float4 pos{7.12f*h, 7.58f*h,8.22f*h, .28f};
        Vec3f v(.02f,.11f,-.08f),vg;
        Mat3x3f F=Mat3x3f::Identity(), A(.03,.01,-.11,.09,.01,.2,.21,-.09,.12),C;
        mlsMpmParticleToGrid(.06,Vec3f(),Vec3f(),1/h,h,Vec3i(16),pos,.28,F,A,Mat3x3f(),v,grid.data());
        float m=0;
        for(auto& x:grid) if(x.w>0){
            m+=x.w;
            x.x/=x.w; x.y/=x.w; x.z/=x.w;
        }
        mlsMpmGridToParticle(Vec3f(),1/h,h,Vec3i(16),.06,grid.data(),pos,vg,F,C);
        float e=0;
        for(int j=0;j<3;j++)for(int k=0;k<3;k++) e=fmaxf(e,fabsf(C(j,k)-A(j,k)));
        std::cout<<h<<" "<<fabsf(m-.28)<<" "<<(vg-v).norm()<<" "<<e<<"\n";
        if(!(e<1e-6 && fabsf(m-.28)<1e-6 && (vg-v).norm()<1e-6)) return 1;
    }
}
