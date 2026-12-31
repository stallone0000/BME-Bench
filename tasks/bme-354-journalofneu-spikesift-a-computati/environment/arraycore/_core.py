"""Within-segment sorting, adapted for external templates."""
import numpy as np
from .detection import extract_waveforms


def detect_and_cluster_spikes(x, aligned, sites):
    data = x.reshape(-1,20,len(sites)).transpose(0,2,1).copy()
    mad_thresholds = -10 * np.median(np.abs(x), axis=0)
    events = []
    for unit, spike_template in enumerate(aligned):
        target_channel = np.argmin(spike_template.min(0))
        closest_channels = np.argsort(
            np.linalg.norm(sites - sites[target_channel], axis=1)
        )[:5]
        from scipy.signal import find_peaks
        spike_positions = find_peaks(-x[:,target_channel], distance=30,
                                     height=-mad_thresholds[target_channel])[0]
        spike_positions = spike_positions[(spike_positions >= 40) & (spike_positions < len(x)-40)]
        dataset = extract_waveforms(data, spike_positions=spike_positions, channels=closest_channels)
        features = dataset.reshape(len(dataset),5,40).min(2)
        template_features = spike_template[:,closest_channels].min(0)
        threshold = template_features @ template_features / 2
        spike_positions = spike_positions[features @ template_features > threshold]
        events.extend((t, unit, 1.) for t in spike_positions)
    return np.array(sorted(events), dtype=np.float64).reshape(-1,3)
