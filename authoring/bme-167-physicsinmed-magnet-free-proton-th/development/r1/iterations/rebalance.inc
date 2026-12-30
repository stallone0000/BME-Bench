        # Use a reserve for calibration and motion. When the integer optimum
        # leaves a narrow margin, revisit both pulse sets with more emphasis
        # on the largest normalized residual after quantization.
        def residuals(plan):
            ids,w = plan
            t = (w@A[ids]).reshape(scenarios,-1)
            b,e = w@B[ids],w@E[ids]
            cp = (progress.T*w)@A[ids] - np.array([[10/3],[20/3]])
            def rms(v):
                return np.sqrt(np.mean(v*v))
            ratios = np.array([rms(t-10),rms(t-t.mean(0)),rms(b),rms(cp),
                               max(thermal(ids)@w)])/cap
            low = np.sort(t)[:,::-1][:,int(.95*t.shape[1])]
            excess = np.maximum(0., [t.max()/13.8-.838,b.max()/10.4-.83,e.max()/12.9-.838,
                                      1.16-low.min()/7.5,1.16-np.mean(t>=9.5,1).min()/.65])
            return ratios,excess

        def grade(plan):
            ratios,excess = residuals(plan)
            return (np.linalg.norm(ratios,32)+3*sum(excess)
                    +5*np.maximum(ratios-.844,0.).sum()+.55*max(ratios[1]-.803,0.))

        starts = sorted((finish(improve(relax())) for _ in range(2)),key=lambda x:x[0])
        best = polish(quantize(starts[0]))[1:]
        power = 15
        standard = cap*np.array([.80,.774,.80,.815,.825])
        for step in range(5):
            ratios,excess = residuals(best)
            if step and max(ratios)<.844 and ratios[1]<.815 and not any(excess):
                break
            goals = standard / (1+np.maximum(ratios-np.array([.82,.79,.82,.82,.82]),0.)*(1.2 if step else 0.))
            start = starts[step%2] if step < 2 else (0.,*best)
            candidate = polish(quantize(finish(start)))[1:]
            best = min(best,candidate,key=grade)
        return best
