        # Compare delivered integer policies with all physical peaks and the
        # lower tails included. Rebalance a difficult plan after rounding.
        cap = np.array([.575,.131,5.95,.55,3.41])
        def risk(plan):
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
            return np.linalg.norm(ratios,32)+3*sum(excess),max(max(ratios),.81+max(excess))

        starts = sorted((finish(improve(relax())) for _ in range(2)),key=lambda x:x[0])
        best = polish(quantize(starts[0]))[1:]
        # Refine with a closer approximation to the worst normalized cost.
        power = 15
        goals = cap * np.array([.8,.8,.80,.82,.825])
        for start in starts:
            candidate = polish(quantize(finish(start)))[1:]
            best = min(best,candidate,key=risk)
            if risk(best)[1]<.835:
                break
        return best
