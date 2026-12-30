"""Tiny shape test for a completed implementation."""
import pipeline

a = dict(parent=[-1,0,0], snv=[0,2,1],
         U=[[.1,.9,0.,0.],[.2,0.,.3,.5]], O=[0.,1.])
if __name__ == '__main__':
    theta, patients = pipeline.evaluate([a])
    (rows, metrics), = patients
    assert len(theta) == 3 and 1 <= len(rows) == len(metrics) <= 12
    assert all(len(v)==3 for v,w in rows)
    assert all(len(m)==5 for m in metrics)
    print("Interface OK")
