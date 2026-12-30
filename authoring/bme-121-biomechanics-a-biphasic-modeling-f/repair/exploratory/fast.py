from pathlib import Path
p=Path("environment/src/NewtonSolver/NewtonSolver.hpp")
s=p.read_text().replace("StateVector state_vector_;","""StateVector state_vector_;
    const ArteryProfileCache* profiles_ = nullptr;
    const GaussIntegration* rule_ = nullptr;
    SolidSkeletonModel* solid_ = nullptr;
    FluidModel* fluid_ = nullptr;""")
p.write_text(s)
for p in [Path("environment/src/NewtonSolver/NewtonSolver.cpp"),Path("solution/NewtonSolver.cpp")]:
    s=p.read_text().replace("numOfDOF)) {}","""numOfDOF)),
      profiles_(&profile_cache), rule_(&gauss_integration),
      solid_(&solid_model), fluid_(&fluid_model) {}""")
    s=s.replace("    for (int i=0; i<d; ++i) {","""    // Each displacement enters two adjacent elements. Accumulate
    // their force and pressure derivatives before bordering the matrix.
    using namespace global_residual_detail;
    J.setZero();
    const double q=x[n], a=x[n+1], b=x[n+2], h=1.e-8*(b-a);
    std::vector<double> u(x.data(),x.data()+n);
    auto local = [&](const ElementData<double>& element) {
      auto fs=make_fluid_state(artery,element,q,a,b);
      auto ss=make_solid_state(artery,element,a,b);
      Eigen::Vector3d v;
      v.head<2>()=-solid_->residual(ss,*rule_)-fluid_->residual(fs,*rule_);
      v[2]=-q*fluid_->inverse_kr(fs,*rule_);
      return v;
    };
    for (int i=0; i<n-1; ++i) {
      auto el=make_element_data(artery,*profiles_,u,i);
      auto base=local(el);
      for (int j=0; j<2; ++j) {
        auto perturbed=el;
        perturbed.u_local[j]+=h;
        Eigen::Vector3d diff=(local(perturbed)-base)/h;
        J.block<2,1>(i,i+j)+=diff.head<2>();
        J(n,i+j)+=diff[2];
      }
    }
    J(n+1,0)=J(n+2,n-1)=-1.;
    for (int i=n; i<d; ++i) {""")
    p.write_text(s)
