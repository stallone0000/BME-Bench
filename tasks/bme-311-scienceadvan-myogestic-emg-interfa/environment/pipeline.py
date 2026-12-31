from typing import Callable


class Pipeline:
    def extract(self, fn: Callable) -> Callable:
        """Register a channels-first feature callback for calibration and streaming."""
        self.on_extract = fn
        return fn

    def train(self, fn: Callable) -> Callable:
        """Register a controller factory taking a (records, targets) pair."""
        self.on_train = fn
        return fn

    def predict(self, fn: Callable) -> Callable:
        """Register a controller update returning a command dictionary."""
        self.on_predict = fn
        return fn

    # --- Transitions ---

    def fit(self, windows, targets):
        records = [self.on_extract(w) for w in windows]
        self.model = self.on_train((np.stack(records), targets))

    def tick(self, windows):
        features = self.on_extract(windows)
        result = self.on_predict(self.model, features)
        return result["command"]


import numpy as np
from conditioning import NotchFilter
from acquisition import bracelet
from recipes.features import describe, rms
from outputs.filters import Controller, GaussianFilter


class Stream:
    def __init__(self, mains):
        self.notch = NotchFilter(2000, mains)
        self.buf = np.zeros((32, 360))

    def push(self, frame):
        x = self.notch.step(bracelet(frame)).T.reshape(2, 16, 72)
        field = (.5*x + x[::-1] + np.roll(x, 1, 1) + np.roll(x, -1, 1)) / 4
        self.buf = np.concatenate((self.buf[:, 72:], field.reshape(32, 72)), axis=1)
        return {"emg": self.buf.copy()}


def vector(x, limit):
    a = np.asarray(x)
    if a.ndim != 1 or a.size > limit or a.dtype.kind not in 'iuf':
        raise ValueError("Invalid vector")
    a = a.astype(float)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite vector")
    return a


class Session:
    def __init__(self, mains, calibration, targets):
        self.pipe = p = Pipeline()
        self.width = None
        self.servo = GaussianFilter(3, 1.)
        self.stream = Stream(mains)

        @p.extract
        def extract(windows):
            emg = windows["emg"]
            level = rms(emg)
            extra = vector(describe(emg, level.copy()), 1100)
            if self.width is None:
                self.width = extra.size
            if extra.size != self.width:
                raise ValueError("Telemetry length changed")
            return np.r_[level, extra]

        @p.train
        def train(data):
            return Controller(*data)

        @p.predict
        def predict(model, features):
            drive = vector(model.step(features), 4)
            if drive.size != 4:
                raise ValueError("Need four drives")
            return {"command": drive}

        stream = Stream(mains)
        p.fit((stream.push(f) for f in calibration), targets)

    def step(self, frame):
        drive = self.pipe.tick(self.stream.push(frame))
        return drive, self.servo(drive)
