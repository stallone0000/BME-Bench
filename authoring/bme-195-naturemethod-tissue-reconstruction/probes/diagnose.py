from pilot import *
for name in ['lane']:
    with threadpool_limits(1):
        for rep in range(40):
            ex=Experiment(2339385298,name,rep)
            d=ex.data
            model=Model(d)
            aims=[];caps=[]
            def predict(t,state):
                if t in (7,4):caps.append(ex.capture(len(caps),aims))
                p=model(inputs(d,t,state,caps.copy()))
                if t in (8,5):aims.append(p.copy())
                return p
            ps,f=Section(d,predict).run()
            norms=np.linalg.norm(f-ex.truth[0],axis=1)
            print(rep,*(round(float(v),6) for v in [norms.mean(), np.median(norms),norms.max(),np.linalg.norm(model.first-ex.truth[0],axis=1).max(),np.linalg.norm((f-ex.truth[0]).mean(0))]),flush=True)
