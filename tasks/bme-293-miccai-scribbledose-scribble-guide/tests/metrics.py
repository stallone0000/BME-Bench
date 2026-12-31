def compute_D_metrics(dose, mask):
    """Compute common DVH points inside a ROI mask."""
    roi = dose[mask > 0]
    
    if roi.size == 0:
        # Return zeros to avoid crash; you can also choose to raise an error
        return {"D1":0.0,"D2":0.0,"D50":0.0,"D95":0.0,"D98":0.0,"D99":0.0,"Dmean":0.0}
        
    return {
        "D1": np.percentile(roi, 99),
        "D2": np.percentile(roi, 98),
        "D50": np.percentile(roi, 50),
        "D95": np.percentile(roi, 5),
        "D98": np.percentile(roi, 2),
        "D99": np.percentile(roi, 1),
        "Dmean": np.mean(roi)
    }


def compute_HI(dose, mask):
    """HI = (D2 - D98) / D50."""
    m = compute_D_metrics(dose, mask)
    return (m["D2"] - m["D98"]) / (m["D50"] + 1e-8)



import numpy as np

def score(probs,dose,truth,marks):
    p,d=probs.astype(float),dose.astype(float)
    t,o=truth
    dt,do=d[t],d[o]
    label=p.argmax(0)+1
    assert np.all(label[marks>0]==marks[marks>0]), "Scribble conflict"
    assert dt.mean()>do.mean(), "Dose ranking"
    assert d.max()<=1.30 and do.mean()<=.125, "Safety"
    coverage = compute_D_metrics(d,t)['D95']
    assert coverage>=.745, "Cold target"
    loss=0
    for i,m in enumerate(truth):
        loss+=.5*(1-2*(p[i]*m).sum()/(p[i].sum()+m.sum()))
    return np.array([loss,
        .5*np.maximum(0,1-dt).dot(np.maximum(0,1-dt))**.5/len(dt)**.5+.5*max(0,1-coverage),
        np.mean(np.maximum(dt-1,0)**2)**.5+.1*compute_HI(d,t),
        .5*do.mean()+.5*np.mean(np.sort(do)[-int(np.ceil(len(do)*.1)):]),
        np.sum(d[~(t|o)]**2)/len(dt)])
