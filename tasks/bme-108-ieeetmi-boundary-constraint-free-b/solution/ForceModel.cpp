#include "Model.h"

void ForceDrivenRegistration::initialize() {
    auto& model = state.emplace<LoadFit>();
    const int m = 3*ns;
    MatrixXd R(m,6);
    Matrix3d I=Matrix3d::Identity();
    for(int i=0;i<ns;i++) {
        Vector3d p=X.row(i);
        R.middleRows<3>(3*i).leftCols<3>()=I;
        for(int k=0;k<3;k++) R.col(k+3).segment<3>(3*i)=I.col(k).cross(p);
    }
    // Remove net force and torque in nodal coordinates.
    MatrixXd proj=R*(R.transpose()*R).inverse();

    // Spectral representation of correlated contact tractions on the capsule.
    MatrixXd cov(ns,ns);
    for(int i=0;i<ns;i++) for(int j=0;j<ns;j++) {
        double r=(X.row(i)-X.row(j)).squaredNorm();
        cov(i,j)=.8*exp(-r/(2*42*42))+.2*exp(-r/(2*28*28));
    }
    SelfAdjointEigenSolver<MatrixXd> eig(cov);
    int dim=0;
    for(int j=0;j<2;j++) {
        const int along=min(ns,65), across=min(ns,42);
        const int size=along+2*across;
        auto& b=model.b[j];
        MatrixXd Q=MatrixXd::Zero(3*n,size+6);
        Vector3d e=axis.row(j), d=e.unitOrthogonal();
        Vector3d dirs[]={e,.23*d,.23*e.cross(d)};
        int c=0;
        for(int k=0;k<3;k++) for(int l=0;l<(k?across:along);l++,c++) {
            int q=ns-l-1;
            double s=sqrt(max(0.,eig.eigenvalues()[q]));
            for(int i=0;i<ns;i++)
                Q.col(c).segment<3>(3*i)=s*eig.eigenvectors()(i,q)*dirs[k];
        }
        auto B=Q.topLeftCorner(m,size);
        MatrixXd correction=proj*(R.transpose()*B);
        B-=correction;
        Q.topRightCorner(m,6)=R*tau;
        Q.topRightCorner(m,6).leftCols<3>()*=2.;
        Q.topRightCorner(m,6).rightCols<3>()*=.02;
        MatrixXd A=m_solver.solve(Q);
        double scale=(j?1.:1.3)*sqrt(n)/max(1.e-12,A.leftCols(size).norm());
        A.leftCols(size)*=scale;
        B*=scale;
        b.loads=Q;
        b.motion=A;
        dim+=Q.cols();
    }
    model.coefficients=VectorXd::Zero(dim);
}
