"""CPU inference on four nonoverlapping crops."""
from pathlib import Path
import json
import numpy as np
import torch
from clinical_ts.models.s4_model import S4Model
from clinical_ts.utils.heads import LearnableQueryAttentionPool1d
from clinical_ts.data.time_series_dataset_transforms import FixedCrop
from clinical_ts.data.time_series_dataset import TimeSeriesDataset


def network():
    return torch.nn.Sequential(
        S4Model(12, None, d_state=8, d_model=24, n_layers=4, l_max=250,
                transposed_input=False, dropout=0., pooling=False),
        LearnableQueryAttentionPool1d(24, 4, 5))


def frozen():
    net = network()
    weights = json.loads(Path(__file__).with_name('parameters.json').read_text())
    net.load_state_dict({k:torch.tensor(v, dtype=torch.float32) for k,v in weights.items()}, assign=True)
    return net.eval().requires_grad_(False)


@torch.no_grad()
def measure(net, batch):
    segments = [FixedCrop(i,i+250)((x,None,None,None,[0,0,1000]))[0]
                for x in batch for i in range(0,1000,250)]
    scores = net(torch.tensor(np.stack(segments), dtype=torch.float32)).numpy()
    return TimeSeriesDataset().aggregate_predictions(
        scores, idmap=np.repeat(np.arange(len(batch)),4))
