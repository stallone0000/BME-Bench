#include "Model.h"

void ForceDrivenRegistration::initialize() {
    auto& model=state.emplace<LoadFit>();
    const int m=ns*3;
    // Dominant elastic response modes with explicit rigid subspace separation.
    MatrixXd C=m_solver.solve(MatrixXd::Identity(3*n,m));
    MatrixXd R(m,6);
    for(int i=0;i<ns;i++) {
        Vector3d v=X.row(i);
        R.middleRows<3>(3*i).leftCols<3>().setIdentity();
        for(int d=0;d<3;d++) R.col(3+d).segment<3>(3*i)=Vector3d::Unit(d).cross(v);
    }
    MatrixXd P=MatrixXd::Identity(m,m)-R*(R.transpose()*R).inverse()*R.transpose();
    int rank=min(115,m-6);
    for(int j=0;j<2;j++) {
        auto& b=model.b[j];
        MatrixXd L=P;
        Vector3d ax=axis.row(j);
        Matrix3d prior=.35*Matrix3d::Identity()+.65*ax*ax.transpose();
        for(int i=0;i<ns;i++) L.middleCols<3>(3*i)=(P.middleCols<3>(3*i)*prior).eval();
        MatrixXd J=C*L;
        SelfAdjointEigenSolver<MatrixXd> eig(J.transpose()*J);
        b.loads=MatrixXd::Zero(3*n,rank+6);
        b.loads.topLeftCorner(m,rank)=L*eig.eigenvectors().rightCols(rank);
        b.loads.topLeftCorner(m,rank)*=(j?3.:4.)*sqrt(n/eig.eigenvalues().tail(rank).sum());
        b.loads.topRightCorner(m,6)=tau*R;
        b.loads.topRightCorner(m,6).leftCols<3>()*=j?1.2:4.;
        b.loads.topRightCorner(m,6).rightCols<3>()*=j?.025:.05;
        b.motion=m_solver.solve(b.loads);
    }
    model.coefficients=VectorXd::Zero(2*(rank+6));
}
