from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'solution/fit.inc'
s=Path('development/r2/third.inc').read_text()
s=s.replace('def polish(plan):','def polish(plan,paired=False):').replace('                u,t = w[p]-delta,w[q]+delta','''                if paired:
                    l,r2 = np.triu_indices(len(ix),1)
                    valid = owner[ix[l]]!=owner[ix[r2]]
                    a,b2 = np.r_[a,ix[l[valid]]],np.r_[b2,ix[r2[valid]]]
                    delta = np.r_[delta,np.zeros(valid.sum())]
                    p,q = owner[a],owner[b2]
                u,t = w[p]-delta,w[q]+delta''')
s=s.replace('        # When reserve is uneven','''        # Allow two simultaneous retimings or range changes without a
        # current transfer. They can couple different branches through a
        # shared ancestor, even when a transfer would be infeasible.
        for step in range(4):
            if quality(best)[0]==0.:
                break
            ratios,_ = risk(best)
            goals = .81*limits/(1+(step+1)*np.maximum(ratios-.824,0.))
            unit = goals[:4]**2
            power = 13
            initial = tuple(x.copy() for x in best)
            if step>=2:
                initial = quantize(finish((0.,best[0],best[1]/1.18)))
            best = min(best,polish(initial,True),key=quality)
        # When reserve is uneven''')
s=s[:s.index('            for step in range(5):')]+'''            # Seek a better motion/thermal compromise by weighting peak
            # heat, distal exposure and motion more heavily in turn.
            for step in range(3):
                goals = .8*limits*np.maximum(1.,(.764/ratios)**(0.6+step*.3))
                unit = goals[:4]**2
                power = 10
                start = (0.,best[0],best[1]/1.18) if step==0 else improve(relax())
                trial = polish(quantize(finish(start)),True)
                updated,_ = risk(trial)
                if quality(trial)[0]==0. and max(updated)<max(ratios) and min(updated)>min(ratios):
                    best,ratios = trial,updated
                    if min(ratios)>=.724:
                        break
        return best
'''
p.write_text(s)
