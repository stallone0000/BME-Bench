import numpy as np

class TimeSeriesDataset:

    def aggregate_predictions(self, preds, targs=None, idmap=None, aggregate_fn=np.mean, verbose=False):
        """
        aggregates potentially multiple predictions per sample (can also pass targs for convenience)
        idmap: idmap as returned by TimeSeriesCropsDataset's get_id_mapping (uses self.get_id_mapping by default)
        preds: ordered predictions as returned by learn.get_preds()
        aggregate_fn: function that is used to aggregate multiple predictions per sample (most commonly np.amax or np.mean)
        """
        idmap = self.get_id_mapping() if idmap is None else idmap
        if idmap is not None and len(idmap) != len(np.unique(idmap)):
            if verbose:
                print('aggregating predictions...')
            preds_aggregated = []
            targs_aggregated = []
            for i in np.unique(idmap):
                preds_local = preds[np.where(idmap == i)[0]]
                preds_aggregated.append(aggregate_fn(preds_local, axis=0))
                if targs is not None:
                    targs_local = targs[np.where(idmap == i)[0]]
                    assert np.all([np.array_equal(t, targs_local[0], equal_nan=True) for t in targs_local])
                    targs_aggregated.append(targs_local[0])
            if targs is None:
                return np.array(preds_aggregated)
            else:
                return (np.array(preds_aggregated), np.array(targs_aggregated))
        elif targs is None:
            return preds
        else:
            return (preds, targs)

    def reconstruct(self, apparent, baseline, field, triggers, leads):
        """Return the cardiac vector in mV at the original sample times."""
        raise NotImplementedError
