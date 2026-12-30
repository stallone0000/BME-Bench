import sys
import numpy as np
import torch

sys.path.insert(0, '/workspace')
from afa.reader import load_reader
from afa.study import Reader
from afa.exam import Exam

torch.set_num_threads(2)
torch.manual_seed(0)
np.random.seed(0)
reader = load_reader(Reader)
N = 18321


def check(arr, shape):
    assert isinstance(arr, np.ndarray) and arr.shape == shape, (type(arr), getattr(arr,'shape',None), shape)
    assert arr.dtype.kind == 'f'
    return np.array(arr, dtype='<f8', order='C', copy=True)


for source in sys.argv[1:]:
    with np.load(source,allow_pickle=False) as raw:
        data = dict(raw)
    logits = check(reader.predict(data['bank']), (5,5,5,5,3))
    exam = Exam(data, logits.copy())
    joint = check(exam.joint(), (N,3,3,3))
    policy = check(exam.policy(joint.copy()), (N,6))
    with open(source+'.bin','wb') as out:
        for arr in (logits,joint,policy):
            arr.tofile(out)
