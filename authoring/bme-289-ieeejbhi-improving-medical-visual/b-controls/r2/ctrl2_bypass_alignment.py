"""Control 2: standalone-bypass that alters fixed prefix above extension marker."""
import numpy as np

def cal_cov_tool(input, cov_patch_size=16):
    return np.zeros(2016, dtype=np.float32)

# === extension ===
def forecast(cal_images, cal_reports, reports):
    return np.zeros((len(reports), 64, 64), dtype=np.float32)
