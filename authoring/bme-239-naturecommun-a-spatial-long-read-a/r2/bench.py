import sys,cProfile,pstats
sys.path[:0]=['/workspace','/tests']
import sim,pipeline
panels=[sim.generate_panel(r,0) for r in sim.REGIME_ORDER]
p=cProfile.Profile()
p.enable()
for d in panels:
    st=pipeline.Stream(d['whitelist'],d['short_reads'],d['starts'])
    for b in d['batches']:
        st.push(b)
p.disable()
for by in ['tottime','cumtime']:
    pstats.Stats(p).strip_dirs().sort_stats(by).print_stats(18)
