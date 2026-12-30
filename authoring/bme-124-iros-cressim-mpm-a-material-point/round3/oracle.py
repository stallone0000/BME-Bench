from pathlib import Path
s=Path('old.cpp').read_text()
s=s.replace('Eigen::Dynamic,11','Eigen::Dynamic,Eigen::Dynamic').replace('Eigen::Matrix<double,1,11>','Eigen::RowVectorXd').replace('Eigen::Matrix<double,11,11>','Eigen::MatrixXd').replace('Row::Zero()', 'Row::Zero(D.cols())').replace('r[10]*r[10]','r[D.cols()-1]*r[D.cols()-1]')
s=s[:s.index('int align')] + '''// The interior dropout cannot reach either edge.
int delay(const Record& data,int c){
    int d=0;
    for(int i=0;i<2;i++){
        d+=!std::isfinite(data.samples[i][c]);
        d-=!std::isfinite(data.samples[data.samples.size()-1-i][c]);
    }
    return d;
}

double exposure(const Trace& y,int t,int c,double lag){
    return (1-lag)*y.rows[t][c]+lag*(t?y.rows[t-1][c]:0.);
}

Info build(const Record& data,const Eigen::VectorXd& x,int iter){
''' + s[s.index('    const int T=data.samples'):]
s=s.replace('align(data,base,','delay(data,').replace('T*C,11','T*C,T+11').replace('2.*k/T','2.*k/(T-1)').replace('for(int c=j;c<j+block.width;c++)\n                D(t*C+c,10)=(data.samples[k][c]-base.rows[t][c])/data.sigma[c];','''for(int c=j;c<j+block.width;c++){
                double y=exposure(base,t,c,x[10+t]);
                D(t*C+c,T+10)=(data.samples[k][c]-y)/data.sigma[c];
                D(t*C+c,10+t)=((t?base.rows[t-1][c]:0.)-base.rows[t][c])/data.sigma[c];
            }''').replace('Ten trial=x;', 'Ten trial=x.head<10>();').replace('decode(x)', 'decode(x.head<10>())').replace('perturbed.rows[t][c]-base.rows[t][c]', 'exposure(perturbed,t,c,x[10+t])-exposure(base,t,c,x[10+t])').replace('Info::Zero()', 'Info::Zero(T+11,T+11)').replace('36,16,7,3,2','250,110,40,12,4')
s=s[:s.index('    Ten x=')] + '''    const int n=10+data.samples.size();
    Eigen::VectorXd x=Eigen::VectorXd::Constant(n,.25);
    x.head<10>().setConstant(.5);
    for(int it=0;it<11;it++){
        Info G=build(data,x,it);
        double damping=it<2?.015:(it<4?.002:.0001);
        for(int j=0;j<n;j++) G(j,j)=G(j,j)*(1+damping)+1;
        Eigen::VectorXd dx=G.topLeftCorner(n,n).ldlt().solve(G.topRightCorner(n,1));
        for(int j=0;j<n;j++)
            x[j]=std::clamp(x[j]+std::clamp(dx[j],-.4,.4),j<10?0.:.02,j<10?1.:.48);
        if(it>=6 && dx.norm()<.00012) break;
    }
    return decode(x.head<10>());
}
}
'''
Path('identify.cpp').write_text(s)
