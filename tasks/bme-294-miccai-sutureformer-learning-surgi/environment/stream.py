"""Batch adapter. One independent sequence per row."""
import sys
import io
import cv2
import numpy as np
import torch
from collate import collate_variable_length
from guidance import construct_guidance_channel
from evaluator import Evaluator, Navigator

def make_batch(records):
    samples, demos, probes, displacements = [], [], [], []
    for rgb, xy, conf, bank, probe, displacement, *_ in records:
        n = len(rgb)
        horizon = bank.shape[1] - n
        images = []
        for frame, (x,y) in zip(rgb, xy):
            guidance = construct_guidance_channel(x, y, xy, conf)
            images.append(np.concatenate([frame.astype(np.float32)/255, guidance], axis=2))
        samples.append(dict(obs_images=torch.tensor(np.array(images)).permute(0,3,1,2),
                            obs_coords=torch.Tensor(xy / [1263,901]), n_obs=n, n_pred=horizon,
                            pred_coords=torch.zeros(horizon,2), pred_conf=torch.zeros(horizon),
                            pred_is_kf=torch.zeros(horizon), patient_id='', trajectory_id=''))
        probes.append(torch.Tensor(probe))
        displacements.append(torch.Tensor(displacement))
        demos.append(torch.Tensor(bank))
    batch = collate_variable_length(samples)
    batch['demos'] = torch.nn.utils.rnn.pad_sequence(
        [x.transpose(0,1) for x in demos], batch_first=True).transpose(1,2)
    batch['probe'] = torch.stack(probes)
    batch['displacement'] = torch.nn.utils.rnn.pad_sequence(
        [x.transpose(0,1) for x in displacements], batch_first=True).transpose(1,2)
    for field, index in (("sweeps",6), ("encoder",7)):
        batch[field] = torch.nn.utils.rnn.pad_sequence(
            [torch.Tensor(rec[index]).transpose(0,1) for rec in records], batch_first=True).transpose(1,2)
    if len(records[0]) == 9:
        batch["live"] = torch.nn.utils.rnn.pad_sequence(
            [torch.Tensor(rec[8]) for rec in records], batch_first=True)
    return batch


class Exchange:
    """One complete plan, then one irreversible reply per load packet."""
    def plan(self, guidance):
        sys.stdout.buffer.write(guidance.contiguous().numpy().tobytes())
        sys.stdout.buffer.flush()

    def read(self, size):
        data = sys.stdin.buffer.read(size * 10 * 4 * 4)
        return torch.from_numpy(np.frombuffer(data, 'f').copy().reshape(size,10,4))

    def commit(self, pixels, trace):
        self.plan(torch.cat((pixels,trace),1))


def configure():
    torch.manual_seed(0)
    np.random.seed(0)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)

if __name__ == '__main__':
    configure()
    policy = Evaluator(Navigator().eval())
    with torch.inference_mode():
        for line in iter(sys.stdin.buffer.readline, b''):
            with np.load(io.BytesIO(sys.stdin.buffer.read(int(line))), allow_pickle=False) as packet:
                items = [tuple(packet["arr_"+str(j+i)] for i in range(8)) for j in range(0,len(packet.files),8)]
            policy._rollout_batch(make_batch(items), Exchange())
