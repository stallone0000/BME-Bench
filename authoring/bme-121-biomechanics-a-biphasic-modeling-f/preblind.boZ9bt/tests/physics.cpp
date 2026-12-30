#include <Eigen/Dense>
#include "NewtonSolver/NewtonSolver.hpp"
#include "Fluid/PermeabilityModels.hpp"
using namespace global_residual_detail;

// A separate shared object, never linked to either submission.
extern "C" int evaluate(int n,double A,double B,double p,double*m,double*x,double*r,double*y){
    std::vector<double> pr(n+1,1),pt(n+1),f(n+1,m[5]);
    for(int i=0;i<=n;i++){
        pt[i]=1+m[4]*(double(i)/n-.5);
        if(m[7]) pr[i]=1/pt[i];
    }
    Artery v(n+1,A,B,p,f,pr,pt);
    GaussIntegration g(2);
    ArteryProfileCache c(v,g);
    FungIsochoricModel iso(m[0],.9925,.418,.0089,.0749,.0295,.0193);
    HybridRevisedVolumetricModel vol(m[1],m[2],m[3]);
    DecomposedConstitutiveModel solid(iso,vol);
    StrainDependentPermeabilityModel fluid(.001*m[6],m[5]);
    auto d=DofLayout::from_num_dofs(n+4);
    GlobalResidualAssembler assembly(d,c,g,solid,fluid);
    Eigen::VectorXd z=Eigen::Map<Eigen::VectorXd>(x,n+4);
    Eigen::Map<Eigen::VectorXd>(r,n+4)=assembly.assemble(v,z);
    if(!y) return 0;
    auto u=extract_displacements(d,z);
    double a=x[n+2], b=x[n+3], q=x[n+1], area=0;
    for(int i=0;i<n;i++){
        auto e=make_element_data(v,c,u,i);
        auto s=make_solid_state(v,e,a,b);
        y[i]=-q*fluid.inverse_kr(make_fluid_state(v,e,q,a,b),g);
        double h=(b-a)/n, grad=(u[i+1]-u[i])/h;
        for(int j=0;j<2;j++){
            double t=(1+g.points()[j])/2;
            auto interp=[&](auto w){return (1-t)*w[0]+t*w[1];};
            double R=a+(i+t)*h,U=interp(e.u_local);
            double lr=1/(1-grad),lt=R/(R-U);
            double phi=1-(1-m[5])/(lr*lt);
            lr*=interp(e.pre_lambda_r);
            lt*=interp(e.pre_lambda_theta);
            double J=lr*lt;
            if(!(J>0 && std::isfinite(J) && phi>0 && phi<1)) return 1;
            area+=R*h*(1-phi);
            auto [sr,st]=solid.compute_stress(U,grad,R,lr,lt,J,s);
            int k=n+2*i+j;
            y[k]=phi; y[k+2*n]=sr; y[k+4*n]=st;
        }
    }
    y[7*n]=area/((B*B-A*A)*(1-m[5]));
    return 0;
}
