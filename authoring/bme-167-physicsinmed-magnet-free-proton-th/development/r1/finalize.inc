        # A discrete local minimum can have one binding peak, especially if
        # a correction on a shared ancestor has to work in two subtrees.
        # Try independent active sets in that case. Rank by reserve shortfall
        # first, then by the normalized errors and tissue peaks.
        def quality(plan):
            ratios,excess = residuals(plan)
            margin = max(np.max(ratios-.845),np.max(excess)-.004,0.)
            return margin,grade(plan)
        for attempt in range(5):
            if quality(best)[0]==0.:
                break
            power = 10
            goals = np.array([.455,.098,4.66,.465,2.78])
            alternative = finish(improve(relax()))
            candidate = polish(quantize(alternative))[1:]
            best = min(best,candidate,key=quality)
            if quality(best)[0]==0.:
                break
            power = 17
            ratios,excess = residuals(best)
            goals = standard / (1+np.maximum(ratios-.823,0.))
            candidate = polish(quantize(finish(alternative)))[1:]
            best = min(best,candidate,key=quality)
        return best
