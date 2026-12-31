import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from kernels import FeatureExtractWithProcess1
from utils_watch import featureExtract
from activity_combination_loader import ActivityCombLoader


def process(raw, fs):
    records = []
    for data in raw:
        channels = FeatureExtractWithProcess1(data, fs)
        records.append(featureExtract(*channels.T, 3 * fs // 2, 0.5, fs))
    loader = ActivityCombLoader(records)
    result = np.asarray(loader.reconstruct(loader.merge_horizontal()), dtype='<f8')
    if result.shape != raw.shape or not np.isfinite(result).all():
        raise ValueError("invalid reconstruction")
    return result


if __name__ == '__main__':
    stream = sys.stdin.buffer
    while header := stream.readline():
        fs, n = map(int, header.split())
        raw = np.frombuffer(stream.read(72 * n), '<f8').reshape(3, n, 3)
        sys.stdout.buffer.write(process(raw, fs).tobytes())
        sys.stdout.buffer.flush()
