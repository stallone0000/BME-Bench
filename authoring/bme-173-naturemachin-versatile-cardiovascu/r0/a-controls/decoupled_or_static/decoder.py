def recover(a):
    # Independent beat decoder with the correct single-frame mixture.
    out=[]
    for t,y in enumerate(a['y'].transpose(1,0,2)):
        l=likelihood(compile_sensor(a,t%4,True),y)
        prob=l*a['prior'][:,None,None]*a['entry'][:,None]*a['init']
        out.append(unit(prob.sum((1,2))))
    return np.stack(out,1)
