from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'solution/fit.inc'
s=Path('development/r2/first.inc').read_text()
s=s.replace('        return best\n','''        # If a peak survives a refit, change the active set as well.
        # Reuse the same physical limits for every observation pattern.
        for attempt in range(2):
            if quality(best)[0]==0.:
                break
            goals = .81*limits
            unit = goals[:4]**2
            power = 10
            seed = finish(improve(relax()))
            trial = polish(quantize(seed))
            best = min(best,trial,key=quality)
            if quality(best)[0]==0.:
                break
            ratios,_ = risk(trial)
            goals = goals / (1+np.maximum(0.,ratios-.8))
            unit = goals[:4]**2
            best = min(best,polish(quantize(finish(seed))),key=quality)
        # When reserve is uneven, prioritize the largest relative burdens.
        # Keep the new integer policy only if it reduces the worst one
        # without losing a safety margin.
        ratios,_ = risk(best)
        if min(ratios)<.724 and quality(best)[0]==0.:
            goals = .8*limits*np.maximum(1.,(.765/ratios)**2)
            unit = goals[:4]**2
            power = 12
            trial = polish(tuple(x.copy() for x in best))
            if quality(trial)[0]==0. and max(risk(trial)[0])<max(ratios):
                best = trial
        return best
''')
p.write_text(s)
