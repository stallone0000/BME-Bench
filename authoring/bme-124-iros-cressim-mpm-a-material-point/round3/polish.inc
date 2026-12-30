// Profile the timing error of each exposure independently. A saturated
// load cell can be very far from the local basin of the joint update.
void resync(const Record& data,const Trace& y,Eigen::VectorXd& x){
    const int n=y.rows.size();
    int lag[]={delay(data,0),delay(data,6)};
    double off[12]{},trend[12]{};
    for(int it=0;it<10;it++){
        double normal[2][3]{},rhs[12][2]{};
        for(int t=0;t<n;t++){
            double best=1e100;
            for(int b=0;b<2;b++){
                int k=t+lag[b];
                if(k<0 || k>=n || !std::isfinite(data.samples[k][6*b])) continue;
                double u=2.*k/(n-1)-1,aa=0,ab=0,bb=0;
                for(int j=b*6;j<b*6+6;j++){
                    double a=((t?y.rows[t-1][j]:0.)-y.rows[t][j])/data.sigma[j];
                    double r=(data.samples[k][j]-y.rows[t][j])/data.sigma[j]-off[j]-trend[j]*u;
                    aa+=a*a; ab+=a*r; bb+=r*r;
                }
                double z=std::clamp(ab/std::max(1e-10,aa),.02,.48);
                double error=bb+z*(aa*z-2*ab);
                if(error<best){ best=error; x[10+t]=z; }
            }
            for(int b=0;b<2;b++){
                int k=t+lag[b];
                if(k<0 || k>=n || !std::isfinite(data.samples[k][6*b])) continue;
                double u=2.*k/(n-1)-1,e=0,res[6];
                for(int j=b*6;j<b*6+6;j++){
                    double r=(data.samples[k][j]-exposure(y,t,j,x[10+t]))/data.sigma[j];
                    res[j%6]=r;
                    double a=r-off[j]-trend[j]*u;
                    e+=a*a;
                }
                double w=1/(1+e/(it<3?600.:32.));
                normal[b][0]+=w; normal[b][1]+=w*u; normal[b][2]+=w*u*u;
                for(int j=b*6;j<b*6+6;j++){
                    rhs[j][0]+=w*res[j%6]; rhs[j][1]+=w*res[j%6]*u;
                }
            }
        }
        for(int j=0;j<12;j++){
            auto [a,b,c]=normal[j/6];
            auto [r,s]=rhs[j];
            double det=std::max(1e-12,a*c-b*b);
            off[j]=(c*r-b*s)/det;
            trend[j]=(a*s-b*r)/det;
        }
    }
}
