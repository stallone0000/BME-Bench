from phantoms import generate_subject, REGIMES, rel_l2
import adapter
for base in [7392051,95082032,57143927]:
    out=[]
    for i,c in enumerate(REGIMES):
        vals=[]
        for s in (0,7,362814-7392051):
            loc,_,truth = generate_subject(c,base+31*i+s)
            vals.append(rel_l2(adapter.calibrate(loc),truth['W']))
        out.append(sum(vals)/3)
    print('W',base,sum(out)/len(out),max(out),out)
