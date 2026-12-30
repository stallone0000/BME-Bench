from pathlib import Path
p=Path('tests/assays.py')
s=p.read_text().replace('    return np.array([np.linalg.norm','''    # Breadth-first numbering makes the positive child of y index 2*y+2.
    def forecast(w):
        prob=L@(w@membership)
        return np.log(prob[4:63:2]/prob[3:62:2])
    prediction=np.sqrt(1.5*W[1:31]@(forecast(q)-forecast(b))**2)
    return np.r_[[np.linalg.norm''').replace('(membership,1)]])','(membership,1)]],prediction]')
p.write_text(s)
p=Path('tests/grader.py')
s=p.read_text().replace('5_array','6_axis').replace('5-Array','6-axis').replace('5-array','6-axis').replace('720, 5','720, 6').replace('120, 5','120, 6').replace('np.full(5,','np.full(6,').replace('"Panel linkage"]','"Panel linkage","Forecast"]').replace('0.113, 0.0915]', '0.113, 0.0915, 0.2]')
p.write_text(s)
p=Path('solution/compress.py')
s=p.read_text().replace('scales=[.16,.10,.14,.12,.16]','scales=[.17,.11,.14,.135,.31]').replace('    out=np.zeros','''    # Derivative of the positive vs negative conditional log odds.
    # In preorder the two child likelihoods lie one subtree apart.
    nodes=np.flatnonzero((P<1/6)&(P>1/192))
    minus=nodes+1
    plus=nodes+np.rint(192*P[nodes]).astype(int)
    pred=R[plus]-R[minus]
    coeff=1.5*P[nodes]/.23**2
    M+=(pred.T@(pred*coeff[:,None]))[np.ix_(cell,cell)]
    out=np.zeros''').replace('err=np.sqrt(P@np.sum(diff**2,axis=1))','''totals=post.sum(1)
        forecast=np.log(totals[plus]/totals[minus])
        err=np.sqrt(P@np.sum(diff**2,axis=1)+coeff@(forecast**2))''')
p.write_text(s)
