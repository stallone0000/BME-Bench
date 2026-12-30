#include "Model.h"

bool ForceDrivenRegistration::update(int iteration) {
    auto& model=any_cast<LoadFit&>(state);
    VectorXd& p=model.coefficients;
    MatrixXd D(hits.size(),p.size());
    VectorXd target(hits.size());
    double blur=4.*pow(.55,iteration);
    for(int i=0;i<(int)hits.size();i++) {
        const Hit& h=hits[i];
        double variance=pow(sigma[h.frame],2)+blur*blur;
        double w=1./(sqrt(variance)*(1.+h.residual.squaredNorm()/(10*variance)));
        // Lag the association and differentiate through the two compliance maps.
        int col=0;
        for(int j=0;j<2;j++) {
            auto& A=model.b[j].motion;
            auto row=D.row(i).segment(col,A.cols());
            row.setZero();
            for(int k=0;k<3;k++) {
                int node=faces(h.face,k);
                row.noalias()+=h.weights[k]*(h.normal.transpose()*A.middleRows<3>(3*node));
            }
            row*=w*(j?phase[h.frame]:1.);
            col+=A.cols();
        }
        target[i]=-w*h.normal.dot(h.residual);
    }
    MatrixXd H=D.transpose()*D;
    H.diagonal().array()+=.74;
    VectorXd step=H.ldlt().solve(D.transpose()*target-.74*p);
    p+=.91*step;
    int col=0;
    for(int j=0;j<2;j++) {
        auto& F=model.b[j].loads;
        force.col(j).noalias()=F*p.segment(col,F.cols());
        col+=F.cols();
    }
    return iteration<19 && (iteration<9 || step.norm()>1.e-5);
}
