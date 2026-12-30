#include "Model.h"
namespace {
struct Basis { MatrixXd F[2],D[2]; VectorXd c; };
}
bool ForceDrivenRegistration::update(int it){
 const int centers=36, count=3*centers, p=count+6;
 if(!it){
   Basis B;
   B.c=VectorXd::Zero(2*p);
   MatrixXd R=MatrixXd::Zero(3*ns,6);
   Points P=X.topRows(ns).rowwise()-X.topRows(ns).colwise().mean();
   for(int i=0;i<ns;i++){
      R.block<3,3>(3*i,0).setIdentity();
      for(int d=0;d<3;d++)
        R.block<3,1>(3*i,3+d)=Vector3d::Unit(d).cross(Vector3d(P.row(i)))/60.;
   }
   MatrixXd G(ns,centers);
   VectorXd dist=VectorXd::Constant(ns,1e9);
   Eigen::Index center=0;
   for(int i=0;i<centers;i++){
     VectorXd d=(P.rowwise()-P.row(center)).rowwise().squaredNorm();
     G.col(i)=(-d.array()/(2*32*32)).exp();
     dist=dist.cwiseMin(d);
     dist.maxCoeff(&center);
   }
   for(int j=0;j<2;j++){
      auto &F=B.F[j];
      F=MatrixXd::Zero(3*n,p);
      F.topLeftCorner(3*ns,6)=tau*R;
      auto L=F.topRightCorner(3*ns,count);
      Vector3d v=axis.row(j), d=v.unitOrthogonal();
      Matrix3d directions;
      directions.col(0)=v;
      directions.col(1)=.32*d;
      directions.col(2)=.32*v.cross(d);
      for(int i=0;i<ns;i++) for(int k=0;k<3;k++)
          L.block(3*i,k*centers,3,centers)=directions.col(k)*G.row(i);
      MatrixXd proj=(R.transpose()*R).ldlt().solve(R.transpose()*L);
      L-=R*proj;
      auto &D=B.D[j];
      D=m_solver.solve(F);
      double scale=sqrt(n)/D.rightCols(count).norm();
      D.rightCols(count)*=scale;
      F.rightCols(count)*=scale;
   }
   state=std::move(B);
 }
 auto &B=std::any_cast<Basis&>(state);
 MatrixXd H=MatrixXd::Zero(2*p,2*p);
 VectorXd rhs=VectorXd::Zero(2*p),row(2*p);
 for(auto &h:hits){
   int k=h.frame;
   double r=h.normal.dot(h.residual);
   double s=sigma[k], c=max(3*s,5*pow(.58,it));
   double w=1/(s*s*(1+h.residual.squaredNorm()/(c*c)));
   row.setZero();
   for(int a=0;a<3;a++){
     int off=3*faces(h.face,a);
     for(int j=0;j<2;j++)
       row.segment(j*p,p).noalias()+=h.weights[a]*(j?phase[k]:1.)*
          B.D[j].middleRows(off,3).transpose()*h.normal;
   }
   H.selfadjointView<Lower>().rankUpdate(row,w);
   rhs-=w*r*row;
 }
 VectorXd reg=VectorXd::Constant(2*p,1.0);
 for(int j=0;j<2;j++)reg.segment(j*p,6).setConstant(.02);
 H.diagonal()+=reg;
 VectorXd dc=H.ldlt().solve(rhs-reg.cwiseProduct(B.c));
 B.c+=dc;
 for(int j=0;j<2;j++)force.col(j)=B.F[j]*B.c.segment(j*p,p);
 return it<10 || dc.norm()>1e-4;
}
