"""Control 6: Valid prefixes, but violates slot capacity (assigns two sentences to slot 0)."""
# APPEND_TO_ENCODER
import numpy as np

def propose(cal_images, cal_reports, images, reports):
    B = len(images)
    queries = np.zeros((B, 4, 8), dtype=np.float32)
    keys = np.zeros((B, 4096, 8), dtype=np.float32)
    mass = np.full((B, 4), 1.0, dtype=np.float32)
    visual = np.zeros((B, 5, 8), dtype=np.float32)
    visual[:, 0, 0] = 5.0
    words = np.zeros((B, 4, 8), dtype=np.float32)
    words[:, :, 0] = 5.0  # all 4 sentences attend ~1.0 to slot 0 -> slot load ~4.0 > 1.0001
    return queries, keys, mass, words, visual
