// Differences within one image cancel the unknown registration velocity.
// Each group of three rows is one marker pair, in nominal noise units.
Design differences(const Record& d,const Ten& center){
    int T=d.samples.size(), C=d.sigma.size();
    auto y=simulate(d.calibration,decode(center));
    Design D=Design::Zero(T*C,11);
    for(int j=0;j<=10;j++){
        Ten probe=center;
        double h=j<10 && center[j]>.99 ? -.003 : .003;
        Trace z;
        if(j<10){
            probe[j]+=h;
            z=simulate(d.calibration,decode(probe));
        }
        for(int t=0;t<T;t++)for(int c=12;c<C;c++){
            double v=exposure(y,t,c,d.phase[t]);
            D(t*C+c,j)=(j==10 ? d.samples[t][c]-v :
                (exposure(z,t,c,d.phase[t])-v)/h)/d.sigma[c];
        }
    }
    Design pairs(T*C*(C/3),11);
    int n=0;
    for(int t=0;t<T;t++)for(int i=12;i<C;i+=3)if(std::isfinite(d.samples[t][i]))
        for(int j=12;j<i;j+=3)if(std::isfinite(d.samples[t][j])){
            pairs.middleRows(n,3)=D.middleRows(t*C+i,3)-D.middleRows(t*C+j,3);
            n+=3;
        }
    return pairs.topRows(n);
}

Ten opticalFit(const Record& d,const Ten& reaction){
    Ten center=reaction;
    // Re-linearize at the best discrete clamp state. The coarse pass
    // allows for curvature of the contact support and the payout law.
    for(double scale:{8.,3.,2.,2.}){
        Design pairs=differences(d,center);
        Ten best=center;
        double lowest=1e100;
        for(int mask=0;mask<1024;mask++){
            Ten candidate=reaction;
            for(int j=0;j<10;j++)
                candidate[j]+=((mask>>j)&1 ? 1 : -1)*(j<6?.065:.024);
            if(candidate.minCoeff()<0 || candidate.maxCoeff()>1)continue;
            Eigen::VectorXd residual=pairs.col(10)-pairs.leftCols(10)*(candidate-center);
            double cost=0;
            for(int i=0;i<residual.size();i+=3){
                double q=residual.segment<3>(i).squaredNorm()/(6*scale*scale);
                cost+=q/(1+q);
            }
            if(cost<lowest){lowest=cost;best=candidate;}
        }
        if(scale<=2 && (best-center).norm()<1e-10)break;
        center=best;
    }
    return center;
}
