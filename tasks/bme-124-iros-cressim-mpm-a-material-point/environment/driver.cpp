#include "api.h"
#include <iostream>
#include <iomanip>
#include <string>

using namespace tissue;
namespace {
std::istream& operator>>(std::istream& in,V& x){return in>>x[0]>>x[1]>>x[2];}
Program readProgram(){
    Program a;
    int n,m,k;
    std::cin>>n>>m>>k>>a.h>>a.dt>>a.tau;
    a.seeds.resize(n);
    a.markers.resize(m);
    a.frames.resize(k);
    for(auto& s:a.seeds) std::cin>>s.x>>s.mass>>s.volume>>s.region;
    for(int& x:a.markers) std::cin>>x;
    for(auto& f:a.frames){
        for(auto& b:f.body) std::cin>>b.center>>b.mass>>b.inertia>>b.free.v>>b.free.w;
        std::cin>>f.radius>>f.start>>f.end;
        for(auto& x:f.line) std::cin>>x.x>>x.y>>x.z;
    }
    return a;
}
}
int main(int argc,char**argv) try {
    std::cin.exceptions(std::ios::failbit|std::ios::badbit);
    std::cout<<std::setprecision(10);
    auto a=readProgram();
    if(argc==2 && std::string(argv[1])=="fit"){
        Record data;
        data.calibration=std::move(a);
        data.sigma.resize(12+3*data.calibration.markers.size());
        for(auto& s:data.sigma) std::cin>>s;
        data.samples.assign(data.calibration.frames.size(),data.sigma);
        for(auto& row:data.samples) for(auto& x:row){
            std::cin>>x;
            if(x==-999) x=NAN;
        }
        data.bank.assign(data.samples.size(),0);
        data.phase.assign(data.samples.size(),.25);
        const auto estimate=identify(data);
        if(data.phase.size()!=data.samples.size() || data.bank.size()!=data.samples.size()) return 2;
        for(auto v:estimate) std::cout<<v<<" ";
        for(auto v:data.phase) std::cout<<v<<" ";
        for(auto v:data.bank) std::cout<<v<<" ";
        std::cout<<"\n";
    } else {
        Params p;
        for(auto& v:p) std::cin>>v;
        auto out=simulate(a,p);
        std::cout<<out.minJ<<" "<<out.maxJ<<"\n";
        for(auto& row:out.rows){
            for(auto v:row) std::cout<<v<<" ";
            std::cout<<"\n";
        }
        for(const auto& q:out.clutch) std::cout<<q[0]<<" "<<q[1]<<" "<<q[2]<<"\n";
        for(size_t i=0;i<out.finalX.size();i++){
            for(int j=0;j<3;j++) std::cout<<out.finalX[i][j]<<" ";
            for(int j=0;j<3;j++) for(int k=0;k<3;k++) std::cout<<out.finalF[i](j,k)<<" ";
            std::cout<<"\n";
        }
    }
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n"; return 1; }
