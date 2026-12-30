// Preserve each original first-division marginal exactly. Extend by the
// conditional transition law when no later evidence is used.
Probabilities infer(const Genome& g) {
    auto rows=first_only(g);
    for(auto& p:g.paths) {
        auto& r=rows[p.id];
        vector<double> a;
        if(p.n_centromere) {
            for(double x:r) for(int j=0;j<4;j++) a.push_back(x/4);
        } else {
            int unit=p.is_circle?1:2;
            auto pmf=[](int n,int k){
                double x=ldexp(1.,-n);
                for(int j=1;j<=k;j++) x*=double(n+1-j)/j;
                return x;
            };
            for(int i=0;i<=2/unit;i++) for(int j=0;j<=2*i;j++) for(int k=0;k<=2*j;k++)
                a.push_back(r[i]*pmf(2*i,j)*pmf(2*j,k));
        }
        r=move(a);
    }
    for(int i=g.paths.size();i<(int)rows.size();i++){
        double b=g.phase_switch,x=rows[i][0],y=rows[i][1];
        rows[i]={x*(1-b),x*b,y*b,y*(1-b)};
    }
    return rows;
}
