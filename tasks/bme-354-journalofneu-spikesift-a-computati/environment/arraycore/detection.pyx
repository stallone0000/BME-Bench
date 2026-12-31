import numpy as np
cimport numpy as cnp
cimport cython
cnp.import_array()

@cython.boundscheck(False)  # Disable bounds-checking for performance
@cython.wraparound(False)   # Disable negative indexing for performance
def extract_waveforms(
    cnp.ndarray[cnp.float32_t, ndim = 3] data, 
    *, 
    cnp.ndarray[cnp.intp_t, ndim = 1] spike_positions, 
    cnp.ndarray[cnp.intp_t, ndim = 1] channels
):
    """
    Extract multi-channel waveform snippets around detected spike times.

    This function:
    - Extracts spike-centered waveforms from a 3D extracellular recording.
    - Uses a fixed 2 ms window: 1 ms before and 1 ms after each spike.
    - Gathers waveforms from a fixed set of spatially nearby channels.
    - Returns a flattened matrix suitable for clustering and visualization.

    All memory access is performed using precomputed offsets and raw pointers
    for cache efficiency and maximum throughput.

    Parameters
    ----------
    data : ndarray of shape (num_samples, recording_channels, samples_per_ms), dtype=float32
        Extracellular recording after DoG filtering and transposition.
    spike_positions : ndarray of shape (num_spikes,), dtype=intp
        Absolute spike times, in sample units (not milliseconds).
    channels : ndarray of shape (num_channels,), dtype=intp
        Channel indices used for waveform extraction (e.g., local neighborhood).

    Returns
    -------
    spike_waveforms : ndarray of shape (num_spikes, 2 * num_channels * samples_per_ms), dtype=float32
        Flattened spike-aligned waveform snippets for each event.
        Each row corresponds to one spike, concatenating selected channels over time.
    """

    # Extract dimensions
    cdef cnp.intp_t num_spikes = spike_positions.shape[0]
    cdef cnp.intp_t num_channels = channels.shape[0]
    cdef cnp.intp_t recording_channels = data.shape[1]
    cdef cnp.intp_t samples_per_ms = data.shape[2]

    # Compute flattened memory block sizes
    cdef cnp.intp_t block_size = recording_channels * samples_per_ms  
    cdef cnp.intp_t waveform_length = 2 * num_channels * samples_per_ms
    
    # Raw pointer to input data for fast memory access
    cdef cnp.float32_t *data_ptr = &data[0,0,0]

    # Allocate output waveform matrix
    cdef cnp.ndarray[cnp.float32_t, ndim = 2] spike_waveforms = np.zeros((num_spikes, waveform_length), dtype = 'float32')
    cdef cnp.float32_t *spike_waveforms_ptr = &spike_waveforms[0,0]

    # Declare loop variables
    cdef cnp.intp_t spike_idx          # Index over spikes
    cdef cnp.intp_t channel_offset     # Index over selected channels
    cdef cnp.intp_t channel_idx        # Absolute channel index
    cdef cnp.intp_t sample_idx         # Index over samples within 1 ms
    cdef cnp.intp_t ms_idx             # Whole millisecond index
    cdef cnp.intp_t offset             # Sub-ms sample index within millisecond
    cdef cnp.intp_t data_idx           # Linearized index into data_ptr
    cdef cnp.intp_t waveform_idx = 0   # Flat write position in output matrix

    # Loop through each detected spike
    for spike_idx in range(num_spikes):
        # Compute ms block and sample offset within that block
        ms_idx = spike_positions[spike_idx] // samples_per_ms
        offset = spike_positions[spike_idx] % samples_per_ms

        # Loop through selected channels (e.g., spatial neighbors)
        for channel_offset in range(num_channels):
            channel_idx = channels[channel_offset]

            # Compute base offset to current (ms, channel)
            data_idx = samples_per_ms * (
                ms_idx * recording_channels + channel_idx
            )

            # 1. Pre-spike: trailing samples of -1ms
            for sample_idx in range(offset, samples_per_ms):
                spike_waveforms_ptr[waveform_idx] = data_ptr[data_idx + sample_idx - block_size]
                waveform_idx += 1

            # 2. Spike-centered: 0ms
            for sample_idx in range(samples_per_ms):
                spike_waveforms_ptr[waveform_idx] = data_ptr[data_idx + sample_idx]
                waveform_idx += 1

            # 3. Post-spike: leading samples of +1ms
            for sample_idx in range(offset):
                spike_waveforms_ptr[waveform_idx] = data_ptr[data_idx + sample_idx + block_size]
                waveform_idx += 1

    return spike_waveforms
