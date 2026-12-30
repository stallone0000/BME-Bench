from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'solution/fit.inc'
s=Path('development/r2/second.inc').read_text().replace('        return best\n','''        # Refit on the active columns for a lower maximum normalized
        # objective, including nonuniform fluence changes before rounding.
        ratios,_ = risk(best)
        if min(ratios)<.724 and quality(best)[0]==0.:
            for step in range(5):
                goals = .8*limits*np.maximum(1.,(.764/ratios)**(0.6+step*.3))
                unit = goals[:4]**2
                power = 10
                start = (0.,best[0],best[1]/1.18) if step==0 else improve(relax())
                trial = polish(quantize(finish(start)))
                updated,_ = risk(trial)
                if quality(trial)[0]==0. and max(updated)<max(ratios) and min(updated)>min(ratios):
                    best,ratios = trial,updated
                    if min(ratios)>=.724:
                        break
        return best
''')
p.write_text(s)
