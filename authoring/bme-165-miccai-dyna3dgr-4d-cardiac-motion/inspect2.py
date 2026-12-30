import inspect
exec(open('/audit/diagnose2.py').read().split('for i in map')[0])
source=inspect.getsource(g._generate_one_sequence).replace('    # Corruptions','    truthg={}\n    # Corruptions').replace('                cine[t, z] =','                truthg[t,z]=(shift,axis,round(scale,3))\n                cine[t, z] =').replace('return case, truth','truth["gh"]=truthg\n    return case,truth')
exec(source,g.__dict__)
def report(ghosts,alpha):
    act={(j,k):(s,a,round(float(alpha[j,k]),3)) for j,k,s,a in ghosts}
    for idx in sorted(act.keys()|truth['gh'].keys()):
        if c['valid'][idx].any() and (act.get(idx,())[:2]!=truth['gh'].get(idx,())[:2] or abs(act[idx][2]-truth['gh'][idx][2])>.04):
            print(idx,act.get(idx),truth['gh'].get(idx))
motion.report=report
exec(inspect.getsource(motion.fit).replace('        x[N+3*T-1:N+3*T-1+T*Z] =','        report(ghosts,alpha)\n        x[N+3*T-1:N+3*T-1+T*Z] ='),motion.__dict__)
exec('for i in map'+open('/audit/diagnose2.py').read().split('for i in map')[1])
