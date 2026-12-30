"""Compare against an externally mounted read-only checkout."""
import numpy as np
from phantom import phantom, REGIMES
import vpr, component, cine

raw=vpr.VisualPlausibilityRefiner.from_file('/source/assets/target_dist.json','MRI-Cardiac')
new=component.ComponentRefiner.from_file('/workspace/cardiac.json','MRI-Cardiac')
count=scores=errors=track_errors=0
for i,name in enumerate(REGIMES):
    data,truth=phantom(name,np.random.SeedSequence([1703,i,0]))
    frames=[]
    for t,(im,lab,pr) in enumerate(zip(*data[:3])):
        args=dict(image=im[None],label_targets={1:'left ventricle',2:'myocardium'},
                  probabilities={1:pr[None,0],2:pr[None,1]})
        old_mask,old_report=raw.refine(lab[None],**args)
        mask,report=new.refine(lab[None],**args)
        assert np.array_equal(mask,old_mask) and report==old_report
        count+=1
        scores+=report['scored_component_count']
        row=cine.inspect_frame(new,im,lab,pr)
        frames.append(row)
        pick=max(row,key=lambda pair: sum(c['log_score'] for c in pair))
        errors+=int(np.linalg.norm(np.subtract(pick[0]['center'],[truth[0][t],truth[1][t]]))>6)
    seen=new.associate(frames,*data[-2:])
    track_errors+=sum(int(np.linalg.norm(np.subtract(row[j][0]['center'],[truth[0][t],truth[1][t]]))>6)
                      for t,(row,j) in enumerate(zip(frames,seen)))
print(count, 'matching masks and full reports,',scores, 'component scores')
print('independent max-density errors',errors,'cycle errors',track_errors)
