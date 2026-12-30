import fit,json,sys
exec(open('/out/normalize.py').read().split('for tag,seed')[0])
tag=sys.argv[1]
for i in map(int,sys.argv[2:]):
    c,target,b=json.load(open('/out/'+tag+'.json'))[i]
    print(i,material(i,dict(holdout=3710489,dev=811391,pilot=502893,fresh=926043)[tag]))
    m,prior=fit.unloaded(c,True)
    x=fit.conditioning(c,m,prior)
    print(x)
    out=fit.transfer(c,x)
    print(errors(fit.trajectory(c,out),list(map(np.array,target)))/np.array(b)/json.load(open('/out/'+tag+'.scale'))[i])
