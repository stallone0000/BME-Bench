cd /workspace/src
cat >> Model.h <<'EOF'
struct Basis {
 MatrixXd loads,motion,coef;
};
EOF
cat > ForceModel.cpp <<'EOF'
#include "Model.h"
void ForceDrivenRegistration::initialize(){
 const int count=32, p=6+3*count;
 Basis z;
 MatrixXd R=MatrixXd::Zero(3*ns,6), L=MatrixXd::Zero(3*ns,p-6);
 Vector3d center=X.topRows(ns).colwise().mean();
 for(int i=0;i<ns;++i){
  R.block<3,3>(3*i,0).setIdentity();
  Vector3d q=X.row(i).transpose()-center;
  for(int d=0;d<3;++d) R.block<3,1>(3*i,3+d)=Vector3d::Unit(d).cross(q);
 }
 VectorXd area=VectorXd::Zero(ns);
 for(int j=0;j<faces.rows();++j){
  Vector3d a=X.row(faces(j,0)),b=X.row(faces(j,1)),c=X.row(faces(j,2));
  for(int k=0;k<3;k++)area[faces(j,k)]+=(b-a).cross(c-a).norm()/6;
 }
 VectorXd dist=VectorXd::Constant(ns,1e10);
 for(int j=0;j<count;++j){
  int idx;dist.maxCoeff(&idx);
  for(int i=0;i<ns;i++){
   double d=(X.row(i)-X.row(idx)).squaredNorm();
   dist[i]=min(dist[i],d);
   L.block<3,3>(3*i,3*j).diagonal().setConstant(area[i]*exp(-d/(2*30.*30.)));
  }
 }
 MatrixXd proj=(R.transpose()*R).ldlt().solve(R.transpose()*L);
 L-=R*proj;
 z.loads=MatrixXd::Zero(3*n,p);
 z.loads.topRows(3*ns)<<tau*R,L;
 z.motion=m_solver.solve(z.loads);
 for(int j=0;j<p;j++){
  double factor=sqrt(n)/z.motion.col(j).norm();
  z.motion.col(j)*=factor;z.loads.col(j)*=factor;
 }
 z.coef=MatrixXd::Zero(p,2);
 state=std::move(z);
}
EOF
cat > ForceDrivenRegistration.cpp <<'EOF'
#include "Model.h"
bool ForceDrivenRegistration::update(int it){
 auto &z=any_cast<Basis&>(state);
 int p=z.loads.cols(),q=it<4?6:p;
 MatrixXd A(hits.size(),2*q);
 VectorXd b(hits.size());
 int i=0;
 for(auto &h:hits){
  int k=h.frame;
  double e=h.normal.dot(h.residual);
  double scale=max(2.7*sigma[k],max(.5,6.*exp(-.35*it)));
  double w=1/(1+pow(e/scale,2))/max(sigma[k],.20);
  A.row(i).head(q).setZero();
  for(int j=0;j<3;j++)
   A.row(i).head(q)+=w*h.weights[j]*h.normal.transpose()*z.motion.block(3*faces(h.face,j),0,3,q);
  A.row(i).tail(q)=phase[k]*A.row(i).head(q);
  b[i++]=-w*e;
 }
 MatrixXd H=A.transpose()*A;
 VectorXd rhs=A.transpose()*b;
 for(int j=0;j<2*q;j++){
  double lambda=j%q<6?.01:36.;
  H(j,j)+=lambda;
  rhs[j]-=lambda*z.coef(j%q,j/q);
 }
 VectorXd dx=H.ldlt().solve(rhs);
 z.coef.topRows(q)+=.9*Map<MatrixXd>(dx.data(),q,2);
 force=z.loads*z.coef;
 return true;
}
EOF
