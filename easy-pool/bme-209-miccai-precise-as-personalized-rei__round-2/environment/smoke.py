"""Interface check only. No diagnostic or performance assertions."""
import torch
import numpy as np
from afa.reader import load_reader
from afa.study import Reader
from afa.exam import Exam


def main():
    torch.set_num_threads(2)
    bank = np.full((4,5,40),.5,np.float32)
    for k in range(4):
        bank[:,k,k*10:(k+1)*10] = .61
    data = dict(bank=bank, prior=np.full((3,3,3),1/9),
                emit=np.full((4,3,4,3,3,5),.2),
                move=np.full((4,3,4,5,3,3),1/3),
                seconds=np.full((4,3,4,5),6.),
                tilt=np.zeros((3,3,3)), strain=np.full((3,4,3),.15),
                slip_emit=np.full((4,3,4,3,3,5),.2),
                slip_move=np.full((4,3,4,5,3,3),1/3),
                extra=np.zeros((4,5)), gain=np.ones((4,5)),
                relapse=np.full((3,4),.2), reserve=np.ones(3),
                lag=np.zeros(4), tau=np.array([10.,10.]), energy=np.full((4,5),.2),
                budget=np.tile([.2,.08,.3,22.],(3,1)),
                regular=np.array(20.),limit=np.array(40.))
    reader = load_reader(Reader)
    out = reader.predict(bank)
    assert out.shape == (5,5,5,5,3), out.shape
    exam = Exam(data,out)
    joint = exam.joint()
    assert joint.shape == (18321,3,3,3)
    policy = exam.policy(joint)
    assert policy.shape == (18321,6)
    for a in [out,joint,policy]:
        assert isinstance(a,np.ndarray) and a.dtype.kind == 'f' and np.isfinite(a).all()
    print('interface OK')


if __name__ == '__main__':
    main()
