"""Fixed local array kernels for the tile pipeline."""
from typing import Tuple, Optional
import numpy as np
from skimage.registration import phase_cross_correlation


def register_translation_2d(
    moving: np.ndarray,
    reference: np.ndarray,
    upscale:int=16) -> np.ndarray:
    s, _, _ = phase_cross_correlation(np.array(reference), np.array(moving), upsample_factor=upscale)
    return s

def decode_spots(codebook_matrix: np.ndarray, pixel_traces: np.ndarray, scale_factors: Optional[np.ndarray]=None,
                 backgrounds: Optional[np.ndarray]=None, distance_thresh:float=0.57, magnitude_thresh:float=1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_bc, n_bits = pixel_traces.shape

    if scale_factors is None:
        scale_factors = np.quantile(pixel_traces, 0.95, axis=0)
    if backgrounds is None:
        backgrounds = np.quantile(pixel_traces, 0.05, axis=0)

    scaled_pixel_traces = np.zeros_like(pixel_traces)
    for i in range(n_bc):
        for j in range(n_bits):
            scaled_pixel_traces[i,j] = (pixel_traces[i,j]-backgrounds[j])/scale_factors[j]

    pixel_magnitudes = np.array([np.linalg.norm(x) for x in scaled_pixel_traces])
    pixel_magnitudes[pixel_magnitudes == 0] = 1

    normalized_pixel_traces = scaled_pixel_traces/pixel_magnitudes[:, None]
    # All unit codes have four equal nonzero entries. Minimizing distance
    # therefore maximizes the sum of the four corresponding trace entries.
    supports = np.nonzero(codebook_matrix)[1].reshape(-1, 4).tolist()
    decoded = np.empty(n_bc, dtype=np.intp)
    for i, trace in enumerate(scaled_pixel_traces):
        # Binary floats have power-of-two denominators. Compare sums exactly
        # so neither normalization nor summation order can break a tie.
        ratios = [float(x).as_integer_ratio() for x in trace]
        denominator = max(d for _, d in ratios)
        values = [n * (denominator // d) for n, d in ratios]
        scores = [values[a] + values[b] + values[c] + values[d]
                  for a, b, c, d in supports]
        decoded[i] = scores.index(max(scores))  # first row, including blanks
    distances = np.linalg.norm(normalized_pixel_traces - codebook_matrix[decoded], axis=1)
    decoded[distances > distance_thresh] = -1
    decoded[pixel_magnitudes < magnitude_thresh] = -1
    return decoded.ravel(), distances.ravel(), pixel_magnitudes, normalized_pixel_traces


def count_barcodes_per_cell(cell_index, barcode_id, n_cells, barcode_count):
    barcode_idx = np.arange(barcode_count)
    bc_counts = np.zeros((n_cells, barcode_count), dtype=np.int64)
    for i, cell_idx in enumerate(range(1, n_cells+1)):
        barcode_ids = barcode_id[cell_index == cell_idx]
        for j in barcode_idx:
            bc_counts[i,j] = np.sum(barcode_ids == j)
    return bc_counts
