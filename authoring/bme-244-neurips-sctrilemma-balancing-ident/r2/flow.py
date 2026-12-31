from pathlib import Path
import sys
d=Path(__file__).parent
t=Path(sys.argv[1])
s=(d/'pilot.py').read_text()
i=s.index('    shift = rng.choice')
j=s.index('    split = sigmoid',i)
s=s[:i]+'''    # Replicate lanes run in opposite directions. Cartridge orientation
    # is shared by condition, with a sublibrary-specific pressure deviation.
    direction = rng.choice([-1., 1.], 2)
    if regime == "Drift":
        direction[1] = -direction[0]
    magnitude = rng.uniform(1.08, 1.24, 2) if regime == "Drift" else rng.uniform(.88, 1.08, 2)
    lane = np.arange(B)
    bias = (1 - 2*(lane % 2)) * (direction*magnitude)[lane//2 % 2] + rng.normal(0, 0.19, B)
'''+s[j:]
(t/'tests/run_eval.py').write_text(s)
s=(d/'fast.sh').read_text()
i=s.index('        def identify()')
j=s.index('        def ratio()',i)
s=s[:i]+'''        # Compare both possible cartridge orientations across each set
        # of paired lanes. Each permutation has identical single-well support.
        def identify():
            pairs = (.73*reference[:,None]+.27*reference[None,:]).reshape(36,g)
            raw = blank[:,None,:]+(1-frac[:,None,:])*pairs
            prob = norm(raw*np.exp(offset()[:,None,:]))
            costs = dev(prob,x[:,None,:],depth[:,None,:]*1.05).reshape(-1,3,6,6)
            def joint(c):
                table = c[:,0,:,:,None]+c[:,1,None,:,:]+c[:,2].transpose(0,2,1)[:,:,None,:]
                return table.reshape(-1,216)
            left = joint(costs)
            right = joint(costs.transpose(0,1,3,2))
            margin = (right.min(1)-left.min(1)).clip(-50,50)
            lane = 1-2*(block%2)
            cond_id = unit%2
            evidence = np.bincount(cond_id[::3],weights=margin*lane[::3],minlength=2)
            polarity = lane*np.where(evidence[cond_id]>0,1,-1)
            chosen = np.where(polarity[::3]>0,left.argmin(1),right.argmin(1))
            return (np.stack(np.unravel_index(chosen,(6,6,6)),1).ravel(),
                    polarity[first_row,None].astype('f'))

        labels, nominal = identify()
        a = np.zeros((n,3),'f')
        prior = np.zeros((m*6,3),'f')
        mass = np.zeros((n,1),'f')
        valve = nominal.copy()
'''+s[j:]
s=s.replace('block,b)-4*valve)/(aggregate(h[:,3,3:4],block,b)+4)', 'block,b)-16*(valve-nominal))/(aggregate(h[:,3,3:4],block,b)+16)')
(t/'solution/solve.sh').write_text(s)
