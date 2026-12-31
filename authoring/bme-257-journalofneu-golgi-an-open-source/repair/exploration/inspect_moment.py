import sys
sys.path[:0]=['/workspace','/tests']
import hidden_phantoms as hp, steering as st, pipeline, numpy as np
text=open('/workspace/steering.py').read()
exec(text.replace('    r += mode[fi] * delta','''    print("SD %.4f SE %.4f w %.3f shift %+.4f" % (scatter,fitted**.5,fitted/(sampling+fitted),delta), (-np.sum(psi*sweep,axis=1)*3/slope).round(3), "center",np.abs(np.mean(np.log(study["width"]))-t.mean()).round(3))
    r += mode[fi] * delta'''),st.__dict__)
for seed,i in [(2435496864,11),(2435496864,10),(20260700,3)]:
 for j in range(6):
    s,_=hp.generate_preparation(i,j,seed)
    st.study=s
    pipeline.run(s)
