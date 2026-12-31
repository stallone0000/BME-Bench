"""GPL-3.0, modified 2026-12-31 for dense, batched slice series."""
import numpy as np

def get_domain_from_keys(keys):
    xvals = []
    for key in keys:
        if 'body' not in key.lower():
            print('Key does not contain the word \'body\': ' + key)
        split_key = key.split('_')[-1].split('-')
        if len(split_key)==1 and 'body' in split_key[0].lower():
            xvals.append(0)
        if len(split_key)>1 and 'body' in split_key[0].lower():
            xvals.append(int(split_key[-1]))
    return np.array(xvals)


def get_patient_slope_for_num_fx(row_data, num_fx):
    xvals = get_domain_from_keys(row_data.keys())
    yvals = np.array(list(row_data.values()))
    assert len(xvals) == len(yvals)
    keep = xvals <= num_fx
    x = xvals[keep] - xvals[keep].mean()
    return (x @ yvals[keep]) / (x @ x)
