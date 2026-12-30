p='balance.cpp'
s=open(p).read().replace('int score;', 'int score, alert;').replace('p.score=z.s;', 'p.score=z.s; p.alert=(z.h>0);')
s=s.replace('    double gap[W], price[W], second[W], low;', '''    double low;
    struct Cdf {
        double gap[W+1], price[W+1], second[W+1];
        double wt;
        int len;
        void init(double *p, int size){
            len=size;
            for(int k=0;k<len;k++) gap[k]=-K*p[k];
        }
        void change(int s, int sign){
            for(int k=s;k<len;k++) gap[k]+=sign;
        }
        void prices(){
            price[len]=second[len]=0;
            for(int k=len-1;k>=0;k--){
                price[k]=price[k+1]+wt*(abs(gap[k]+1)-abs(gap[k]));
                second[k]=second[k+1]+wt*(abs(gap[k]+2)-abs(gap[k]+1));
            }
        }
        double pair_cost(int s,int t) const {
            return price[min(s,t)]+second[max(s,t)];
        }
        double cost() const {
            double v=0;
            for(int k=0;k<len;k++) v+=abs(gap[k]);
            return wt*v;
        }
    } full, group[2];''').replace('wd=.12, wc;', 'wd=.12;')
a=s.index('        for(int k=p.score;')
b=s.index('    void search',a)
s=s[:a]+'''        full.change(p.score,sign);
        group[p.alert].change(p.score,sign);
    }
    void prices(){
        full.prices();
        for(auto &g:group) g.prices();
    }
'''+s[b:]
s=s.replace('val+=price[z.s];','val+=full.price[z.s]+group[p.alert].price[z.s];')
s=s.replace('price[min(p.s,q.s)]+second[max(p.s,q.s)];','''full.pair_cost(p.s,q.s);
            val+=u.alert==v.alert ? group[u.alert].pair_cost(p.s,q.s)
                 : group[u.alert].price[p.s]+group[v.alert].price[q.s];''')
s=s.replace('for(int k=0;k<w;k++) v+=wc*abs(gap[k]);','v+=full.cost()+group[0].cost()+group[1].cost();')
s=s.replace('for(int k=0;k<w;k++) gap[k]=-K*cdf[k];','''full.init(cdf,w);
        for(int j=0;j<2;j++) group[j].init(cdf+w+j*(w+1),w+1);''')
s=s.replace('    double optimum=', '''    double by_status=.0005*K*2*(w+1);
    for(int k=w;k<3*w+2;k++) by_status+=abs(K*cdf[k]-round(K*cdf[k]));
    double optimum=''')
s=s.replace('e.wc=1.35*n/denom*min(1.,.18+.22*sweep);','''double scale=n*min(1.,.18+.22*sweep);
            e.full.wt=1.25*scale/denom;
            for(auto &g:e.group) g.wt=.88*scale/by_status;''')
open(p,'w').write(s)
p='decoder.py'
s=open(p).read().replace('    n = len(sites)','''    split = state[:,:,0].sum(1).reshape(6,4,-1).sum(0)
    stratified = np.stack([split[0],split[1:].sum(0)]).cumsum(1)
    n = len(sites)''').replace('        cdf,out]', '        np.r_[cdf,stratified.ravel()],out]')
open(p,'w').write(s)
p='../tests/measure.py'
s=open(p).read().replace('    return np.r_[loss/len(data),ratio]', '''    split = np.zeros((2,len(pmf)))
    for (_,h),both in law.alpha.items():
        split[int(h>0)] += both[0].sum(1)
    observed = np.zeros_like(split)
    for _,h,_,s in ledger:
        observed[int(h>0),s] += 1/16
    p,q = split.cumsum(1), observed.cumsum(1)
    strata = np.abs(p-q).mean()/(0.0005+np.abs(p-np.rint(16*p)/16).mean())
    return np.r_[loss/len(data),ratio,strata]''')
open(p,'w').write(s)
p='../tests/verify.py'
s=open(p).read().replace("'prefix')","'prefix','escalation')").replace('1.2])','1.2,1.6])').replace('1.25])','1.25,1.65])')
open(p,'w').write(s)
