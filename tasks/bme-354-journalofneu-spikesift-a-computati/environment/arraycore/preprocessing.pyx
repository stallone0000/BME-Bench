import numpy as np
cimport numpy as cnp
cimport cython
cnp.import_array()

ctypedef cnp.int16_t DTYPE_T

@cython.boundscheck(False)  # Disable bounds-checking for performance
@cython.wraparound(False)   # Disable negative indexing for performance
def apply_bandpass_filter(
    *, 
    cnp.ndarray[DTYPE_T, ndim = 2] raw_data, 
    cnp.ndarray[cnp.float32_t, ndim = 2] filtered_data, 
    cnp.intp_t narrow, 
    cnp.intp_t wide, 
    cnp.float32_t detection_polarity
):
    """
    Apply a Difference-of-Gaussians (DoG) bandpass filter to extracellular voltage recordings.

    This function applies two approximated Gaussian filters using four recursive box filters,
    and subtracts them to produce a bandpass effect. It supports polarity inversion for
    detecting both positive and negative spikes. The implementation is fully in-place,
    memory-efficient, and optimized for cache performance and CPU throughput.

    Parameters
    ----------
    raw_data : ndarray of shape (num_samples + 8 * wide, recording_channels), dtype=DTYPE_T
        Input voltage signal. Must include 4 * wide extra samples on both sides to prevent boundary artifacts.
    filtered_data : ndarray of shape (num_samples, recording_channels), dtype=float32
        Output buffer to store the bandpass-filtered signal. Modified in-place.
    narrow : int
        Width parameter (in samples) for the narrow Gaussian approximation.
    wide : int
        Width parameter (in samples) for the wide Gaussian approximation.
    detection_polarity : float
        Scalar applied to the signal prior to spike detection.

    Returns
    -------
    None
        The filtered output is written directly to filtered_data.
    """
    
    # Extract dimensions
    cdef cnp.intp_t num_samples = raw_data.shape[0]
    cdef cnp.intp_t recording_channels = raw_data.shape[1]

    # Convert spatial filter widths to flattened buffer offsets
    cdef cnp.intp_t narrow_offset = 4 * narrow * recording_channels
    cdef cnp.intp_t wide_offset = 4 * wide * recording_channels

    # Allocate circular buffer sizes as powers of 2 for efficient modular indexing
    cdef cnp.intp_t narrow_buffer_size = 2 ** int(
        np.ceil(np.log2(2 * narrow_offset + 4 * recording_channels))
    )
    cdef cnp.intp_t wide_buffer_size = 2 ** int(
        np.ceil(np.log2(2 * wide_offset + 4 * recording_channels))
    )

    # Create bitmasks for fast circular indexing (avoids modulus operator)
    cdef cnp.intp_t narrow_mask = narrow_buffer_size - 1
    cdef cnp.intp_t wide_mask = wide_buffer_size - 1

    # Initialize circular buffer indices
    cdef cnp.intp_t narrow_prev_idx = (-2 * narrow_offset) & narrow_mask
    cdef cnp.intp_t narrow_curr_idx = 0
    cdef cnp.intp_t narrow_next_idx = (4 * recording_channels) & narrow_mask
    cdef cnp.intp_t wide_prev_idx = (-2 * wide_offset) & wide_mask
    cdef cnp.intp_t wide_curr_idx = 0
    cdef cnp.intp_t wide_next_idx = (4 * recording_channels) & wide_mask

    # Raw memory pointers for efficient access
    cdef DTYPE_T *raw_ptr = &raw_data[0, 0]
    cdef cnp.float32_t *filtered_ptr = &filtered_data[0, 0]

    # Allocate circular filter buffers and expose raw pointers
    cdef cnp.ndarray[cnp.float32_t, ndim = 1] narrow_buffer = np.zeros(narrow_buffer_size, dtype = 'float32')
    cdef cnp.float32_t *narrow_buffer_ptr = &narrow_buffer[0]
    cdef cnp.ndarray[cnp.float32_t, ndim = 1] wide_buffer = np.zeros(wide_buffer_size, dtype = 'float32')
    cdef cnp.float32_t *wide_buffer_ptr = &wide_buffer[0]

    # Precompute normalization constants for recursive filters
    cdef cnp.float32_t narrow_weight = -detection_polarity / (2 * narrow + 1) ** 4
    cdef cnp.float32_t wide_weight = detection_polarity / (2 * wide + 1) ** 4

    # Declare loop variable
    cdef cnp.intp_t sample_idx

    # Zero-initialize the first filtered sample per channel
    for sample_idx in range(recording_channels):
        filtered_ptr[sample_idx] = 0

    # Phase 1: Warm-up pass to fill recursive buffers with initial state
    for sample_idx in range(recording_channels + wide_offset * 2):
        # Advance circular indices
        narrow_prev_idx = (narrow_prev_idx + 4) & narrow_mask
        narrow_curr_idx = (narrow_curr_idx + 4) & narrow_mask
        narrow_next_idx = (narrow_next_idx + 4) & narrow_mask
        wide_prev_idx = (wide_prev_idx + 4) & wide_mask
        wide_curr_idx = (wide_curr_idx + 4) & wide_mask
        wide_next_idx = (wide_next_idx + 4) & wide_mask

        # Insert next raw sample into buffer (zero-padded on left edge)
        narrow_buffer_ptr[narrow_next_idx] = (
            raw_ptr[sample_idx - wide_offset + narrow_offset] 
            if sample_idx - wide_offset + narrow_offset >= 0 else 0
        )
        wide_buffer_ptr[wide_next_idx] = raw_ptr[sample_idx]

        # Apply three recursive filter stages (final output after 4th stage)
        narrow_buffer_ptr[narrow_next_idx + 1] = narrow_buffer_ptr[narrow_curr_idx + 1] + (
            narrow_buffer_ptr[narrow_next_idx] - narrow_buffer_ptr[narrow_prev_idx]
        )
        narrow_buffer_ptr[narrow_next_idx + 2] = narrow_buffer_ptr[narrow_curr_idx + 2] + (
            narrow_buffer_ptr[narrow_next_idx + 1] - narrow_buffer_ptr[narrow_prev_idx + 1]
        )
        narrow_buffer_ptr[narrow_next_idx + 3] = narrow_buffer_ptr[narrow_curr_idx + 3] + (
            narrow_buffer_ptr[narrow_next_idx + 2] - narrow_buffer_ptr[narrow_prev_idx + 2]
        )
    
        wide_buffer_ptr[wide_next_idx + 1] = wide_buffer_ptr[wide_curr_idx + 1] + (
            wide_buffer_ptr[wide_next_idx] - wide_buffer_ptr[wide_prev_idx]
        )
        wide_buffer_ptr[wide_next_idx + 2] = wide_buffer_ptr[wide_curr_idx + 2] + (
            wide_buffer_ptr[wide_next_idx + 1] - wide_buffer_ptr[wide_prev_idx + 1]
        )
        wide_buffer_ptr[wide_next_idx + 3] = wide_buffer_ptr[wide_curr_idx + 3] + (
            wide_buffer_ptr[wide_next_idx + 2] - wide_buffer_ptr[wide_prev_idx + 2]
        )

        # Accumulate filtered result into first row (per-channel buffer)
        filtered_ptr[sample_idx % recording_channels] += (
            (narrow_buffer_ptr[narrow_next_idx + 3] - narrow_buffer_ptr[narrow_prev_idx + 3]) * narrow_weight +
            (wide_buffer_ptr[wide_next_idx + 3] - wide_buffer_ptr[wide_prev_idx + 3]) * wide_weight
        )

    # Phase 2: Main loop for all remaining samples
    for sample_idx in range(recording_channels + wide_offset * 2, num_samples * recording_channels):
        # Advance circular indices
        narrow_prev_idx = (narrow_prev_idx + 4) & narrow_mask
        narrow_curr_idx = (narrow_curr_idx + 4) & narrow_mask
        narrow_next_idx = (narrow_next_idx + 4) & narrow_mask
        wide_prev_idx = (wide_prev_idx + 4) & wide_mask
        wide_curr_idx = (wide_curr_idx + 4) & wide_mask
        wide_next_idx = (wide_next_idx + 4) & wide_mask

        # Insert next raw sample
        narrow_buffer_ptr[narrow_next_idx] = raw_ptr[sample_idx - wide_offset + narrow_offset]
        wide_buffer_ptr[wide_next_idx] = raw_ptr[sample_idx]

        # Apply recursive filter stages
        narrow_buffer_ptr[narrow_next_idx + 1] = narrow_buffer_ptr[narrow_curr_idx + 1] + (
            narrow_buffer_ptr[narrow_next_idx] - narrow_buffer_ptr[narrow_prev_idx]
        )
        narrow_buffer_ptr[narrow_next_idx + 2] = narrow_buffer_ptr[narrow_curr_idx + 2] + (
            narrow_buffer_ptr[narrow_next_idx + 1] - narrow_buffer_ptr[narrow_prev_idx + 1]
        )
        narrow_buffer_ptr[narrow_next_idx + 3] = narrow_buffer_ptr[narrow_curr_idx + 3] + (
            narrow_buffer_ptr[narrow_next_idx + 2] - narrow_buffer_ptr[narrow_prev_idx + 2]
        )
    
        wide_buffer_ptr[wide_next_idx + 1] = wide_buffer_ptr[wide_curr_idx + 1] + (
            wide_buffer_ptr[wide_next_idx] - wide_buffer_ptr[wide_prev_idx]
        )
        wide_buffer_ptr[wide_next_idx + 2] = wide_buffer_ptr[wide_curr_idx + 2] + (
            wide_buffer_ptr[wide_next_idx + 1] - wide_buffer_ptr[wide_prev_idx + 1]
        )
        wide_buffer_ptr[wide_next_idx + 3] = wide_buffer_ptr[wide_curr_idx + 3] + (
            wide_buffer_ptr[wide_next_idx + 2] - wide_buffer_ptr[wide_prev_idx + 2]
        )

        # Compute and store final filtered output
        filtered_ptr[sample_idx - wide_offset * 2] = filtered_ptr[sample_idx - wide_offset * 2 - recording_channels] + (
            (narrow_buffer_ptr[narrow_next_idx + 3] - narrow_buffer_ptr[narrow_prev_idx + 3]) * narrow_weight +
            (wide_buffer_ptr[wide_next_idx + 3] - wide_buffer_ptr[wide_prev_idx + 3]) * wide_weight
        )

