from pathlib import Path
p=Path('../a-controls')
s=(p/'cauchy.cpp').read_text().replace('  Rows D[10];','''  // Estimate a continuous acquisition phase from all visible marker
  // pairs. Pair differences cancel the frame's registration exactly.
  // Robust initialization by median, followed by vector Cauchy IRLS.
  VectorXd phase(n);
  for(int t=0;t<n;t++){
   std::vector<double> estimates;
   std::vector<Vector3d> a,b;
   for(int i=12;i<m;i+=3)for(int j=12;j<i;j+=3){
    if(!std::isfinite(r.samples[t][i])||!std::isfinite(r.samples[t][j]))continue;
    Vector3d slope,res;
    for(int k=0;k<3;k++){
     double diff=y[t][i+k]-y[t][j+k];
     slope[k]=((t?y[t-1][i+k]-y[t-1][j+k]:0.)-diff)/r.sigma[i];
     res[k]=(r.samples[t][i+k]-r.samples[t][j+k]-diff)/r.sigma[i];
    }
    if(slope.squaredNorm()<1.e-8)continue;
    estimates.push_back(slope.dot(res)/slope.squaredNorm());
    a.push_back(slope); b.push_back(res);
   }
   std::sort(estimates.begin(),estimates.end());
   double z=estimates.empty()?.25:estimates[estimates.size()/2];
   for(int pass=0;pass<10;pass++){
    double xx=0,xy=0,scale=std::max(2.3,120*std::pow(.4,iter));
    for(size_t i=0;i<a.size();i++){
     double w=1/(1+(b[i]-z*a[i]).squaredNorm()/(3*scale*scale));
     xx+=w*a[i].squaredNorm(); xy+=w*a[i].dot(b[i]);
    }
    if(xx>0)z=std::clamp(xy/xx,.02,.48);
   }
   phase[t]=z;
  }
  auto expose=[&](Rows& x){
   for(int t=n-1;t>=0;t--)for(int c=0;c<m;c++)
    x[t][c]=(1-phase[t])*x[t][c]+phase[t]*(t?x[t-1][c]:0.);
  };
  expose(y);
  Rows D[10];''').replace('D[l]=simulate(r.calibration,q).rows;', 'D[l]=simulate(r.calibration,q).rows; expose(D[l]);').replace('60*std::pow(.32,iter)','260*std::pow(.36,iter)').replace('iter<10','iter<15')
(p/'adapted.cpp').write_text(s)
