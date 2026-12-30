from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'solution/fit.inc'
s=Path('development/r2/trial1.inc').read_text().replace('8*DT','20*DT').replace('.42,.10,4.22,.40,3.06','.414,.075,4.26,.354,3.17').replace('power = 7','power = 10').replace('h**22','h**30').replace('1.54/goals[4])*(h**21','2.1/goals[4])*(h**29').replace('(h/goals[4])**22','(h/goals[4])**30')
s=s.replace('        goals = np.array([.455,.098,4.66,.465,2.78])\n        power = 10\n','').replace('        D = (target-target.mean(1,keepdims=True)).reshape(k,-1)\n','').replace('        E = block(2).reshape(k,-1)\n','')
s=s.replace('def exact(A,M,lin):','def exact(A,M,lin,lin_all):').replace('values.append(exact(A,M,lin))','values.append(exact(A,M,lin,lin_all))')
s=s.replace('paths & (dt>=0)','paths & (np.arange(n)[:,None]>=np.arange(n))')
p.write_text(s)
