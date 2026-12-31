import numpy as np, torch, time, sys
from phantom_gen import generate_exam
from grade import score_exam
from acquisition import recover
from prior import Codec
torch.set_num_threads(2)
codec=Codec()
def project(img):
    x=torch.from_numpy(img.reshape(-1,1,64,64)).float()
    return codec.decode_stage_2_outputs(codec.encode_stage_2_inputs(x)).numpy().reshape(img.shape)
def test(f,exams):
    res=[]
    for Q,anchors in exams:
        P=np.empty_like(Q)
        P[::4]=anchors
        M=np.arange(17)%4!=0
        P[M]=project(f(anchors,Q).reshape(12,8,64,64))
        res.append(list(score_exam(P,Q).values()))
    return np.array(res)
def show(res):
    for i,row in enumerate(list(res)+[res.mean(0),res.max(0)]):
        print('%2d'%i, np.round(row*[1000]*1,3))
if __name__=='__main__':
    exams=[]
    for j in range(12):
        cfg,Q,k,shot,sigma=generate_exam(j,0)
        anchors=recover(k,shot,sigma).numpy()
        exams.append((Q,anchors))
    show(test(lambda x,q:q[np.arange(17)%4!=0],exams))
