"""Run extensions without importing grading logic into the candidate interpreter."""
import sys
import io
import numpy as np
import torch
sys.path.insert(0,'/workspace')
from models.replay import ReplayEncoder
from dataset.replay import ReplaySampler
from models import AutoregressiveDecoder,ConditionLinearDiscriminator
from models.lstm_based import LSTMBasedModel
from dataset.sampler import IPSWeightedSampler

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
np.random.seed(0)
torch.manual_seed(0)
assert issubclass(ReplayEncoder,LSTMBasedModel) and issubclass(ReplaySampler,IPSWeightedSampler)
out = sys.stdout.buffer
sys.stdout = sys.stderr

while True:
    size = sys.stdin.buffer.readline()
    if not size:
        break
    packet = np.load(io.BytesIO(sys.stdin.buffer.read(int(size))),allow_pickle=False)
    k = int(packet['count'])
    chosen = np.asarray(ReplaySampler.sources(packet['embedding'],int(packet['target']),k))
    assert chosen.dtype.kind in 'iu'
    net = ReplayEncoder(1,3,6,10)
    dec = AutoregressiveDecoder(20,6)
    critic = ConditionLinearDiscriminator(k+1,1,20,12)
    for prefix,module in zip('abc',(net,dec,critic)):
        module.double().eval()
        module.load_state_dict({key:torch.from_numpy(packet[prefix+key]) for key in module.state_dict()})
    d,c,x,y = [torch.from_numpy(packet[key]) for key in ('domain','demo','x','y')]
    matrices = net.responses(dec,critic,c,x,y,d)
    assert len(matrices)==4
    weights = ReplaySampler.compress(matrices,d.numpy(),y.numpy())
    reply = io.BytesIO()
    np.savez(reply,chosen,weights,*matrices)
    out.write(('%d\n'%reply.tell()).encode())
    out.write(reply.getvalue())
    out.flush()
