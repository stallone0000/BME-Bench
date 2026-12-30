#include "bridge.cpp"
extern "C" int audit(int n,double a0,double b0,const double* m,double P,const double* row,double* out){
    using namespace global_residual_detail;
    std::vector<double> rad(n+1,1),circ(n+1),phi(n+1,m[5]);
    for(int i=0;i<=n;i++){
        circ[i]=1+m[4]*(double(i)/n-.5);
        if(m[7]) rad[i]=1/circ[i];
    }
    Artery v(n+1,a0,b0,P,phi,rad,circ);
    GaussIntegration g(2);
    ArteryProfileCache cache(v,g);
    FungIsochoricModel iso(m[0],.9925,.418,.0089,.0749,.0295,.0193);
    HybridRevisedVolumetricModel vol(m[1],m[2],m[3]);
    DecomposedConstitutiveModel solid(iso,vol);
    StrainDependentPermeabilityModel fluid(.001*m[6],m[5]);
    auto layout=DofLayout::from_num_dofs(n+4);
    StateVector sv(layout);
    Eigen::Map<const Eigen::VectorXd> x(row,n+4);
    sv.apply_increment(v,x-sv.from_artery(v),1.);
    GlobalResidualAssembler assembly(layout,cache,g,solid,fluid);
    auto residual=assembly.assemble(v,x.eval());
    if(!residual.allFinite() || residual.cwiseAbs().maxCoeff()>1e-7 ||
       residual.tail(2).cwiseAbs().maxCoeff()>1e-8) return 1;
    double a=v.a(),b=v.b(),h=(b-a)/n,area=0;
    if(!(a>0 && b>a && v.q()<0)) return 2;
    for(int i=0;i<n;i++){
        auto el=make_element_data(v,cache,v.u_s(),i);
        auto fs=make_fluid_state(v,el,v.q(),a,b);
        auto ss=make_solid_state(v,el,a,b);
        out[i]=-v.q()*fluid.inverse_kr(fs,g);
        double du=(row[i+1]-row[i])/h;
        if(!(du<1 && out[i]>0)) return 3;
        for(int j=0;j<2;j++){
            double t=.5*(1+g.points()[j]), r=a+h*(i+t);
            auto interp=[t](auto z){return (1-t)*z[0]+t*z[1];};
            double u=interp(el.u_local),lr=1/(1-du),lt=r/(r-u);
            double fluidpart=1-(1-m[5])/(lr*lt);
            area+=h*r*(1-fluidpart);
            lr*=interp(ss.pre_lambda_r);
            lt*=interp(ss.pre_lambda_theta);
            if(!(lr*lt>0 && fluidpart>0 && fluidpart<1)) return 4;
            int l=n+2*i+j;
            out[l]=fluidpart;
            std::tie(out[l+2*n],out[l+4*n])=solid.compute_stress(u,du,r,lr,lt,lr*lt,ss);
        }
    }
    return std::abs(area/((b0*b0-a0*a0)*(1-m[5]))-1)<=1e-6 ? 0:5;
}
