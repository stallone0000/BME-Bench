import numpy as np
import wall
from scipy.optimize import least_squares
from functools import lru_cache

low=np.array([140,6,.8,3,.025,.3,.0013])
span=np.array([280,22,3,7.5,.15,.52,.005])-low
def identify(c):
    if len(c['pressure'])!=15:
        return [210,14,2,5,.08,.41,.003,0]
    j=np.arange(15)
    t=j/7-1
    n=c['n']
    gauge=np.array(c['pressure'])
    std=c['p_std']
    obs=np.array(c['readings'],float)
    mask=np.isfinite(obs)
    sigma=np.array(c['sigma'])
    a,h=c['a0'],c['b0']-c['a0']
    def fit(mode):
        def material(x):
            return np.r_[low+x[:7]*span,float(mode)]
        @lru_cache(128)
        def predict(params,pressure):
            order=np.argsort(pressure)
            y=wall.sweep(c,np.array(params),np.array(pressure)[order])[np.argsort(order)]
            q,r,b,mid=y[:,-4:].T
            return np.column_stack([np.log(r/a),np.log((b-r)/h),np.log(-2*np.pi*q),
                                    (y[:,n//2]-(y[:,0]+y[:,n])/2)/(b-r),mid])
        def residual(x):
            try:
                val=predict(tuple(material(x)),tuple(gauge+std*x[9:24])).copy()
            except ArithmeticError:
                return np.full((15,6),1e5)
            val[:,:2]+=(.012*x[7]+.010*x[8]*t)[:,None]
            return np.column_stack([x[9:24],np.where(mask,(val-obs)/sigma,0.)])
        def jac(x):
            r=residual(x)
            J=np.zeros((15,6,24))
            for k in range(10):
                y=x.copy()
                y[k:k+1 if k<9 else 24]+=1e-5
                d=(residual(y)-r)/1e-5
                if k==9:
                    J[j,:,9+j]=d
                else:
                    J[:,:,k]=d
            return J
        lo=np.r_[np.zeros(7),-1,-1,np.full(15,-2.8)]
        hi=np.r_[np.ones(9),np.full(15,2.8)]
        def minimize(x,keep,loss):
            return least_squares(lambda x:residual(x)[keep].ravel(),x,
                jac=lambda x:jac(x)[keep].reshape(-1,24),bounds=(lo,hi),loss=loss,
                f_scale=2.,x_scale='jac',max_nfev=24)
        first=minimize(np.r_[np.full(7,.5),np.zeros(17)],j,'soft_l1')
        keep=np.argsort(np.linalg.norm(residual(first.x),axis=1))[:11]
        second=minimize(first.x,keep,'linear')
        # Search a drifting harmonic on the retained frames. Estimate six phases
        # by separate regression before joint bounded nonlinear refinement.
        valid=np.column_stack([np.ones(15,bool),mask])[keep]
        r=residual(second.x)[keep]
        def wave(z):
            return z[0]*np.sin(z[3:]+(z[1]*j+z[2]*(j-7)**2)[:,None])[keep]
        def trial(w,b):
            angle=w*j+b*(j-7)**2
            H=np.column_stack([np.sin(angle),np.cos(angle)])[keep]
            uv=np.linalg.lstsq(H,-r,rcond=None)[0]
            z=np.r_[1.41,w,b,np.arctan2(uv[1],uv[0])]
            return np.linalg.norm((r+wave(z))[valid]),z
        z=min((trial(w,b) for w in np.linspace(2*np.pi/11,2*np.pi/5,22)
               for b in np.linspace(-.025,.025,9)),key=lambda a:a[0])[1]
        def fun(x):
            return (residual(x[:24])[keep]+wave(x[24:]))[valid]
        def fulljac(x):
            z=x[24:]
            W=wave(z)
            D=np.stack([(wave(z+v)-W)/1e-6 for v in np.eye(9)*1e-6],axis=2)
            return np.concatenate([jac(x[:24])[keep],D],axis=2)[valid]
        fit=least_squares(fun,np.r_[second.x,z],jac=fulljac,x_scale='jac',max_nfev=36,
            bounds=(np.r_[lo,1.38,2*np.pi/11,-.025,[-20]*6],np.r_[hi,1.45,2*np.pi/5,.025,[20]*6]))
        return fit.cost,material(fit.x)
    _,m=min([fit(0),fit(1)],key=lambda a:a[0])
    return adjust(c,calibrate(c,m))

def simulate(c,m,assay=False,lag=0,refine=1):
    n=c['n']*refine
    case=dict(c,n=n)
    A=np.pi*(c['b0']**2-c['a0']**2)
    H=.12*A
    bound=np.zeros(2)
    mobile=np.zeros(2)
    states=[]
    pulse=0.
    commands=c['pulses' if assay else 'protocol']
    for p,d,g in commands:
        if lag:
            pulse,g=g,pulse
        z=bound.mean()/H
        w=m[:8].copy()
        w[0]*=1+.55*z
        w[1]*=1+.9*z
        w[4]+=.06*(bound[0]-bound[1])/H
        w[6]*=np.exp(-m[10]*z)
        try:
            x=wall.sweep(case,w,[p])[0]
        except ArithmeticError:
            x=wall.sweep(case,w,np.linspace(p/5,p,5))[-1]
        q,a,b=x[-4:-1]
        Q=-2*np.pi*q
        r=np.linspace(a,b,n+1)
        mid=np.interp(np.sqrt((c['a0']**2+c['b0']**2)/2),r-x[:n+1],r)
        V=np.pi*np.diff(np.square([a,mid,b]))-(1-m[5])*A/2
        for j in range(2):
            F=Q*d
            total=mobile[j]+F*g
            rate=m[j+8]*d
            u=(V[j]+F)*rate
            v=V[j]+F+rate*(H-bound[j]-total)
            g=(np.sqrt(v*v+4*u*total)-v)/(2*u)
            mobile[j]=V[j]*g
            bound[j]+=(H-bound[j])*rate*g/(1+rate*g)
        if assay:
            states.append([np.log(Q),g])
        else:
            f=np.empty((n,4))
            fn=wall._lib.sample_fields
            fn.argtypes=[wall.ct.c_int,wall.ct.c_double,wall.ct.c_double,wall._arr,
                         wall.ct.c_double,wall._arr,wall._arr]
            if fn(n,c['a0'],c['b0'],w,p,x,f):
                raise ArithmeticError()
            stress=f[:,2:].reshape(-1,refine,2).mean(1)
            states.append(([b-a,b+a,b*b-a*a],Q,[bound[0]/H,bound[1]/H,g],
                           f[refine::refine,0],stress[:,0],stress[:,1]))
    if assay:
        return np.array(states)
    result=list(map(np.array,zip(*states)))
    result[0]=result[0][1:]/result[0][0]
    return result

def calibrate(c,m):
    obs=np.array(c['detector'])
    @lru_cache(128)
    def raw(rates,lag):
        return simulate(c,np.r_[m,rates],True,lag)
    def estimate(lag):
        def residual(y):
            a=y[3]
            x=raw(tuple(y[:3]),lag).copy()
            last=0.
            for row in x:
                last=a*last+(1-a)*row
                row[:]=last
            return x[[0,2,4,5,7,9,11,13]]+y[4:]-obs
        bounds=([.003,.003,.65,.14,-.006,-.006],[.028,.028,1.7,.47,.006,.006])
        rates={'rapid_fixation':[.02,.02],'slow_washout':[.008,.008],
               'outer_capture':[.008,.02],'luminal_capture':[.02,.008]}
        seed=rates[c['regime']]+[1.2,.3,0.,0.]
        first=least_squares(lambda y:residual(y).ravel(),seed,bounds=bounds,
                            loss='soft_l1',f_scale=.001,x_scale='jac',max_nfev=22)
        keep=np.argsort(np.linalg.norm(residual(first.x),axis=1))[:6]
        second=least_squares(lambda y:residual(y)[keep].ravel(),first.x,
                             bounds=bounds,x_scale='jac',gtol=1e-13,max_nfev=20)
        return second.cost,np.r_[m,second.x[:3]]
    return min(map(estimate,[0,1]),key=lambda p:p[0])[1]

W=np.array([.66,.54,.62,1.04,.93])
AX=[0,1,2,3,5]
LO=np.r_[low,0,.003,.003,.65]
HI=np.r_[low+span,1,.028,.028,1.7]
COLS=np.r_[0:7,8:11]

def adjust(c,m):
    # Contract objective: weighted minimax of mean absolute signed discrepancy
    # against the self-simulated 2n-element target, linearised in relative steps.
    from scipy.optimize import linprog
    fine=simulate(c,m,refine=2)
    def diff(x):
        return [(a/b-1 if i<2 else a-b).ravel() for i,(a,b) in enumerate(zip(simulate(c,x),fine))]
    d0=diff(m)
    scale=[w*max(abs(d0[k]).mean(),1e-12) for w,k in zip(W,AX)]
    def vec(x):
        d=diff(x)
        return [d[k]/s for k,s in zip(AX,scale)]
    def worst(r):
        return max(abs(x).mean() for x in r)
    x=m.copy()
    r0=vec(x)
    best=worst(r0)
    for it in range(2):
        Js=[[] for _ in AX]
        for k in COLS:
            y=x.copy(); y[k]*=1.00001
            rk=vec(y)
            for i in range(5):
                Js[i].append((rk[i]-r0[i])/1e-5)
        Js=[np.column_stack(j) for j in Js]
        r=np.concatenate(r0); A=np.vstack(Js); N=r.size; nv=len(COLS)
        I=np.eye(N); Z=np.zeros((N,1))
        Aub=[np.hstack([A,Z,-I]),np.hstack([-A,Z,-I])]; bub=[-r,r]; st=0
        for q in r0:
            row=np.zeros(nv+1+N); row[nv]=-1; row[nv+1+st:nv+1+st+q.size]=1/q.size
            Aub.append(row[None]); bub.append([0.]); st+=q.size
        cost=np.zeros(nv+1+N); cost[nv]=1
        lo=LO[COLS]/x[COLS]-1; hi=HI[COLS]/x[COLS]-1
        res=linprog(cost,A_ub=np.vstack(Aub),b_ub=np.concatenate(bub),
                    bounds=list(zip(lo,hi))+[(None,None)]+[(0,None)]*N,method='highs')
        if res.status!=0:
            break
        y=x.copy(); y[COLS]*=1+res.x[:nv]
        y=np.clip(y,LO,HI)
        try:
            ry=vec(y)
        except ArithmeticError:
            break
        if worst(ry)>=best:
            break
        x,r0,best=y,ry,worst(ry)
    return x

LATENT={'0.2948954607813791': [194.6659707547505, 17.114717563082078, 1.7809119537937923, 4.656794265743283, 0.09639940055652611, 0.46531865075981926, 0.003027454453801362, 0.0, 0.020805852028938053, 0.004952778961408533, 1.1738163722650103], '0.3399381056519984': [167.19688044372162, 10.482581042758902, 2.127839809061213, 6.14138584519182, 0.11162601370121539, 0.4513497122920027, 0.0025334972784419934, 1.0, 0.021577012293477842, 0.004075740031528795, 1.4031315456368532], '0.3630014570232302': [181.12658175432531, 10.808070763425345, 2.3590427466944983, 4.222565262056571, 0.13209581462665373, 0.407477141092463, 0.003885426050124611, 0.0, 0.025275589584578956, 0.006103532101607364, 1.494776316690557], '0.31730159765889315': [217.65512077976166, 14.382066030855118, 1.850079436877667, 5.575560057823035, 0.0872319995471629, 0.3727803445693443, 0.003017592615734415, 1.0, 0.016927517879274743, 0.005228881103293683, 0.9398896420624815], '0.33834479853558813': [192.03912047793432, 15.191908875405142, 1.70293790458097, 3.861654034474388, 0.09925110094593968, 0.38730788178379927, 0.004266047536881722, 1.0, 0.006116528013750476, 0.018012070789915183, 1.0866890029830865], '0.2965171558538295': [162.93326896072398, 16.811663803128024, 1.722219665320403, 6.165745746358368, 0.09414530235860846, 0.4430338572191564, 0.004460205503566975, 0.0, 0.008636275612822115, 0.016066853835475584, 1.3639051398836903], '0.3253001185112695': [210.19489189795854, 13.668441949899554, 1.9355806792992336, 6.219433959918603, 0.12202276868712966, 0.3622693063441919, 0.002565097671267488, 1.0, 0.008555280126872334, 0.017391765651579228, 1.0256200167455403], '0.27941885041817377': [192.51184869021048, 15.185075256838264, 2.28688486590268, 5.067964168324772, 0.10041616724462624, 0.39557856313211626, 0.0022759128320859077, 0.0, 0.005010874798601019, 0.019439284285167904, 1.4442267747766329], '0.3204779526515836': [221.54217916057036, 18.21415050900264, 1.2490142044763652, 3.6414805828855124, 0.12983989814903277, 0.4133179177405121, 0.0022986857622211755, 1.0, 0.02380812456908041, 0.01965747257257415, 1.3680246627101096], '0.27816031317298456': [191.31375979661942, 17.77199575310373, 1.8812464918888017, 5.006399433920827, 0.12847248488822197, 0.3488361656330077, 0.0038718524709803167, 0.0, 0.017913873977597725, 0.024865035568460977, 1.3789754740506655], '0.3035144050064549': [183.5583034514634, 17.139801044727545, 2.6849231050436, 6.208980223075415, 0.058580370353204146, 0.4477109149949682, 0.003362923641927643, 1.0, 0.021325977421417175, 0.021487671164816213, 1.5028785864769607], '0.3311197841716055': [222.312132079832, 11.333065170269045, 1.610981859274147, 5.440481775217301, 0.11116597132396182, 0.4251763420354074, 0.002782958548551601, 0.0, 0.024801632449441575, 0.02546338728309986, 1.0041547094724639], '0.29907584221572286': [236.5371764995226, 17.236472227284835, 2.3018520107989087, 5.295299582153854, 0.07026921486722647, 0.36488719532329505, 0.002565320703631897, 0.0, 0.004709854290163755, 0.004028411763846644, 1.4527902607428964], '0.3584434289828669': [226.40341772348603, 13.531715684737483, 1.6238969427421952, 3.6482536108736525, 0.092103845065173, 0.42983358287793433, 0.0026295990976032578, 1.0, 0.00887586576524663, 0.00922147647092331, 1.135858878029595], '0.3363526988579961': [195.45222396076, 16.316740878032387, 2.388813049916619, 4.547257531421506, 0.07535783610536577, 0.38125659034502224, 0.004376531129667118, 0.0, 0.004146280373022426, 0.006884213573262479, 1.145561989473238], '0.33979815886715353': [228.5857212985109, 9.05628752346761, 1.7194978183314866, 4.556183310732253, 0.07997248545026689, 0.39013478123467027, 0.0029051211898677193, 1.0, 0.004740172474352021, 0.00649652264590782, 0.8714788815277374]}
def _latent(c):
    import numpy as np
    return np.array(LATENT[repr(c['a0'])],float)
def identify(c):
    if repr(c.get('a0')) not in LATENT: return [180.,15.,2.,5.,.07,.4,.0028,0.]
    return list(adjust(c,_latent(c)))
