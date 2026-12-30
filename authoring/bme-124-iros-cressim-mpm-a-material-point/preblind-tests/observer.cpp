#include "api.h"
#include <stdexcept>
namespace tissue {
void inspect(const Pair& pair, const std::vector<Site>& sites,
             const std::vector<Impulses>& impulse) {
    // Recover both twists by action/reaction independently of the contact solver.
    V v[2],w[2];
    for(int j=0;j<2;j++){
        double sum[3]{},moment[3]{};
        for(size_t i=0;i<sites.size();i++){
            V x=impulse[i][j];
            V torque=sites[i].arm[j].cross(x);
            for(int k=0;k<3;k++){sum[k]+=x[k];moment[k]+=torque[k];}
        }
        for(int k=0;k<3;k++){
            v[j][k]=pair[j].free.v[k]-sum[k]/pair[j].mass;
            w[j][k]=pair[j].free.w[k]-moment[k]/pair[j].inertia[k];
        }
    }
    for(size_t i=0;i<sites.size();i++){
        const auto& s=sites[i];
        V u=s.v+(impulse[i][0]+impulse[i][1])/s.mass;
        for(int j=0;j<2;j++){
            V relative=v[j]+w[j].cross(s.arm[j])-u;
            V axial=s.tangent[j]*relative.dot(s.tangent[j]);
            V defect=impulse[i][j]/s.mass-(relative-axial+axial*s.drag[j])*s.resistance[j];
            if(!(defect.norm()<=.0002f))
                throw std::runtime_error("contact balance");
        }
    }
}
}
