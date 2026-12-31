import numpy as np
from clinical_ts.data.time_series_dataset_transforms import Compose, VectorTransform
from clinical_ts.data.time_series_dataset import TimeSeriesDataset


def check(x):
    assert isinstance(x,np.ndarray) and x.dtype == np.float64 and x.shape == (1000,3)
    assert np.isfinite(x).all() and np.max(np.abs(x)) <= 8
    return x


def restore(leads, field, triggers):
    transform = Compose([VectorTransform(field, triggers)])
    (apparent, baseline), *_ = transform((leads,None,None,None,[0,0,1000]))
    cardiac = TimeSeriesDataset().reconstruct(
        check(apparent), check(baseline), field, triggers, leads)
    return baseline, check(cardiac)
