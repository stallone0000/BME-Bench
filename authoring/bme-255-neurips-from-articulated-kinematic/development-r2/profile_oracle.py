import action_utils as a, suite_gen as g, numpy as np, cProfile,pstats
clips = [g.generate_scored_clip(i%4,i) for i in range(24)]
p=cProfile.Profile()
p.enable()
for c in clips:
    x=a.reconstruct(*(c[k] for k in ['pixels','enc','f','baseline','sigma']))
    print(np.mean(abs(x-c['Q']),axis=0).round(3))
p.disable()
pstats.Stats(p).strip_dirs().sort_stats('tottime').print_stats(20)
