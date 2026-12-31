import contextlib
import sys
import numpy as np
import pandas as pd
from drift.tabular import Evidence, TabularDriftCalculator
from drift.unify import Monitor


class Service:
    def __init__(self, atlas, labels, stats, wards):
        self.engine = TabularDriftCalculator()
        self.engine.add_drift_stat("studies", Evidence(), include_stat_name=False)
        self.engine.prepare({"studies": atlas})
        self.monitor = Monitor(atlas, labels, stats, wards)
        self.wards = wards

    def update(self, studies):
        evidence = self.engine.predict({"studies": studies})["studies"]
        out = np.asarray(self.monitor.step(evidence), dtype='<f8')
        if out.shape != (self.wards, 9):
            raise ValueError("expected one row of nine values per ward")
        return out


def read(*shape):
    return np.frombuffer(sys.stdin.buffer.read(int(np.prod(shape))*8), '<f8').reshape(shape).copy()


def run():
    stream = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        while True:
            header = sys.stdin.buffer.readline()
            if not header:
                return
            b, m, days = map(int, header.split())
            service = Service(read(7, m, 12), read(7, m, 3),
                              pd.DataFrame(read(2, 12), index=['mean', 'std']), b)
            for _ in range(days):
                n = int(sys.stdin.buffer.readline())
                stream.write(service.update(read(b, n, 12)).tobytes())
                stream.flush()


if __name__ == '__main__':
    run()
