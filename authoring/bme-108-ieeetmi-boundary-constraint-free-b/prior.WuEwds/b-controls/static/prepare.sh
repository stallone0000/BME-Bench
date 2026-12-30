cat > /workspace/src/ForceDrivenRegistration.cpp <<'EOF'
#include "Model.h"
bool ForceDrivenRegistration::update(int it){
 Matrix3d A=Matrix3d::Identity(); Vector3d b=Vector3d::Zero();
 for(auto &h:hits){
  double e=h.normal.dot(h.residual),w=1/(1+e*e/9);
  A+=w*h.normal*h.normal.transpose(); b-=w*e*h.normal;
 }
 Vector3d step=A.ldlt().solve(b);
 for(int i=0;i<ns;i++)force.block<3,1>(3*i,0)+=tau*step;
 return it<14;
}
EOF
