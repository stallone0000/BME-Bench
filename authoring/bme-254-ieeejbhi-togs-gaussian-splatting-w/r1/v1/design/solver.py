from pathlib import Path
a=Path(__file__).resolve().parents[1]
root=a.parents[1]
old=root/'easy-pool'/(a.name+'__round-0')
new=root/'tasks'/a.name
s=(old/'solution/solve.sh').read_text()
s=s.replace('const double *bias,double delta,','const double *bias,const double *response,double delta,').replace('double *ds,double *db)', 'double *ds,double *db,double *dc)')
s=s.replace('    std::vector<Tap> cache;\n    cache.reserve(N*128);\n    std::vector<double> trans(H*H);','''    int M=H*H;
    // Retain conic Jacobians across detector history for the reverse sweep.
    static thread_local std::vector<std::vector<Tap>> jac;
    jac.resize(F);
    std::vector<double> T(F*M,1.), pred((F+1)*M), err(F*M), blur(F*M);''')
s=s.replace('        std::fill(trans.begin(),trans.end(),1.);','''        double *trans = T.data()+f*M;
        auto &cache = jac[f];''')
s=s.replace('        for(int j=0;j<H*H;++j) {','''        const double lag=response[2*f], trail=response[2*f+1];
        for(int j=0;j<M;++j) {
            int z=f*M+j;
            double spill=0.;
            if(j%H>=1) spill+=.45*(1-trans[j-1]);
            if(j%H>=2) spill+=.33*(1-trans[j-2]);
            if(j%H>=3) spill+=.22*(1-trans[j-3]);
            blur[z]=spill-(1-trans[j]);
            double mixed=1-trans[j]+trail*blur[z];
            pred[z+M]=mixed+lag*(pred[z]-mixed);''')
s=s.replace('double e=1-trans[j]+bg-image[j]', 'double e=pred[z+M]+bg-image[j]').replace('trans[j]*=d;', 'err[z]=d;')
s=s.replace('        for(auto &p:cache) {','''        alpha+=N; bias+=G*G; db+=G*G; image+=M;
    }
    std::vector<double> dI(M);
    for(int f=F-1;f>=0;--f) {
        const double lag=response[2*f], trail=response[2*f+1];
        double *trans=T.data()+f*M;
        std::fill(dI.begin(),dI.end(),0.);
        for(int j=0;j<M;++j) {
            int z=f*M+j;
            double mixed=1-trans[j]+trail*blur[z];
            dc[2*f]+=err[z]*(pred[z]-mixed);
            if(f>0) err[z-M]+=lag*err[z];
            double l=err[z]*(1-lag);
            dc[2*f+1]+=l*blur[z];
            dI[j]+=l*(1-trail);
            if(j%H>=1) dI[j-1]+=.45*l*trail;
            if(j%H>=2) dI[j-2]+=.33*l*trail;
            if(j%H>=3) dI[j-3]+=.22*l*trail;
        }
        for(auto &p:jac[f]) {''')
s=s.replace('double l=trans[p.j];','double l=trans[p.j]*dI[p.j];').replace('da[p.i]', 'da[f*N+p.i]').replace('        da+=N; alpha+=N; bias+=G*G; db+=G*G; image+=H*H;','')
s=s.replace('        size = [N*K,B,2*F,F*G*G]','''        C = F
        size = [N*K,B,2*F,F*G*G,2*C]''').replace('.72,.49]', '.72,.49,.32/np.sqrt(F/C)]').replace('.09,1.,0.,0.]','.09,1.,0.,0.,.22]').replace('-2.,-.24]','-2.,-.24,.02]').replace('2.,.24]','2.,.24,.46]')
s=s.replace('p,r,s,b = np.split','p,r,s,b,c = np.split').replace('b.reshape(F,G,G)','b.reshape(F,G,G),c.reshape(C,2)').replace('p,r,s,b = unpack(x)','''p,r,s,b,c = unpack(x)
            resp = np.repeat(c,F//C,axis=0)
            dc = np.zeros_like(resp)''')
s=s.replace('ptr(b),ct.c_double(delta)','ptr(b),ptr(resp),ct.c_double(delta)').replace('ptr(ds),ptr(db))','ptr(ds),ptr(db),ptr(dc))')
s=s.replace('            val += regularize(r-1,dr,.045)','''            dc = dc.reshape(C,-1,2).sum(axis=1)
            val += regularize(c-.225,dc,np.array([.055,.055]))
            # Robust variation prior admits changes in either readout channel.
            h = np.diff(c,axis=0)
            strength = np.array([.042,.066])
            root = np.sqrt(h*h+.016**2)
            val += np.sum(strength*root)
            dc[1:] += strength*h/root
            dc[:-1] -= strength*h/root
            val += regularize(r-1,dr,.039)''').replace('regularize(c-.225,dc,np.array([.055,.055]))','regularize(c-.225,dc,.055)')
s=s.replace('(dp,dr,ds,db)', '(dp,dr,ds,db,dc)').replace('p,r,s,_ = unpack','p,r,s,_,_ = unpack')
s=s.replace('-.01,-.12','-.01,-.32').replace('(.15,15),(.054,27),(.042,20)','(.15,19),(.054,32),(.031,25)').replace('diff(u,g,.56)','diff(u,g,.31)').replace('diff(p.T,dp.T,.026)','diff(p.T,dp.T,.019)')
s=s.replace('            return model(q).reshape(N,K)','''            # Permit a second front. Use residual temporal coherence along
            # each branch to distinguish it from isolated fitting noise.
            fitted = model(q)
            residuals = y-fitted
            U,D,V = np.linalg.svd(residuals,full_matrices=False)
            energy = np.maximum(D**2 - .105**2,0.)/(D**2+1e-10)
            smooth = (U * (D*energy)[:,None,:]) @ V
            return np.maximum(fitted+smooth,0.).reshape(N,K)''')
s=s.replace('regularize(p-target,dp,5.)','regularize(p-target,dp,4.)')
(new/'solution/solve.sh').write_text(s)
strong=s.replace('C = F','C = 1').replace('(.15,19),(.054,32),(.031,25)','(.15,20),(.054,34),(.031,26)')
(a/'a-controls/strong_competent_baseline/run.sh').write_text(strong)
