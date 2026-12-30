from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'solution/fit.inc'
s=Path('development/r2/trial2.inc').read_text().replace('20*DT','11*DT').replace('.414,.075,4.26,.354,3.17','.410,.078,4.18,.353,3.13').replace('power = 10','power = 9')
s=s.replace('                return value+penalty*(diff@diff), du+2*penalty*(diff@design)','''                smooth = max(value,1.e-16)**(1/power)
                return smooth+penalty*(diff@diff), du*(smooth/(power*max(value,1.e-16)))+2*penalty*(diff@design)''').replace('(3.,160.)','(.4,18.)')
s=s.replace('            for step in range(30):','            for step in range(22):').replace('[:180]','[:125]').replace('[:190]','[:115]').replace('for it in range(85)','for it in range(60)')
s=s.replace('        starts = [finish(improve(relax())) for _ in range(2)]\n        candidates = [polish(quantize(state)) for state in starts]\n        return min(candidates,key=lambda plan:evaluate(*plan))','''        candidates = []
        for _ in range(3):
            state = finish(improve(relax()))
            candidate = polish(quantize(state))
            candidates.append(candidate)
            if evaluate(*candidate)<1.15:
                break
        return min(candidates,key=lambda plan:evaluate(*plan))''')
p.write_text(s)
