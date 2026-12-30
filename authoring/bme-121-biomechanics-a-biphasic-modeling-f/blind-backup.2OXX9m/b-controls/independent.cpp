#include "NewtonSolver/NewtonSolver.hpp"

#include <Eigen/Dense>
#include <stdexcept>

Solver::Solver(const int &numOfDOF,
               const ArteryProfileCache& profile_cache,
               const GaussIntegration& gauss_integration,
               SolidSkeletonModel& solid_model,
               FluidModel& fluid_model)
    : residual_assembler_(DofLayout::from_num_dofs(numOfDOF), profile_cache, gauss_integration, solid_model, fluid_model),
      state_vector_(DofLayout::from_num_dofs(numOfDOF)) {}

bool Solver::NewtonMethod(Artery &v,const int &limit,const double &tol,const double relax) {
    using namespace Eigen;
    const int n=v.numOfNodes(), size=n+3;
    VectorXd initial=state_vector_.from_artery(v), z=initial;
    // Solve for an outward flow in microunits. Balance the pressure equation
    // against the integrated forces using the reference wall thickness.
    z[n]=-1e6*residual_assembler_.compute_flow_rate(v);
    auto raw=[&](VectorXd w) {w[n]*=-1e-6; return w;};
    auto F=[&](const VectorXd& w){
        VectorXd f=residual_assembler_.assemble(v,raw(w));
        f[n]*=v.b0()-v.a0();
        return f;
    };
    MatrixXd D(size,size);
    for(int it=0;it<limit;it++){
        VectorXd f=F(z);
        if(!f.allFinite()) return false;
        if(f.cwiseAbs().maxCoeff()<tol*.9){
            state_vector_.apply_increment(v,raw(z)-initial,1);
            return true;
        }
        for(int k=0;k<size;k++){
            VectorXd t=z;
            double h=k==n ? .01 : 2e-9;
            t[k]+=h;
            D.col(k)=(F(t)-f)/h;
        }
        VectorXd increment=D.colPivHouseholderQr().solve(-f);
        double step=relax;
        while(step>1e-8){
            VectorXd trial=z+step*increment;
            if(trial[n]>0 && trial[n+1]>0 && trial[n+2]>trial[n+1] &&
               F(trial).squaredNorm()<f.squaredNorm()){
                z=trial;
                break;
            }
            step*=.5;
        }
        if(step<=1e-8) return false;
    }
    return false;
}
