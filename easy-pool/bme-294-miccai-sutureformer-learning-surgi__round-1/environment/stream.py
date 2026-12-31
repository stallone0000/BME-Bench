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
    for rgb, xy, conf, bank, probe, displacement in records:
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
    return batch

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
                items = [tuple(packet["arr_"+str(j+i)] for i in range(6)) for j in range(0,len(packet.files),6)]
            result = policy._rollout_batch(make_batch(items))
            for array in result:
                sys.stdout.buffer.write(array.contiguous().numpy().tobytes())
            sys.stdout.buffer.flush()
