"""NumPy file format over nonseekable pipes."""

import numpy as np


class Stream:
    def __init__(self, pipe):
        self.read = pipe.read
        self.write = pipe.write


def send(pipe, value):
    np.lib.format.write_array(Stream(pipe), value, allow_pickle=False)


def receive(pipe):
    return np.lib.format.read_array(Stream(pipe), allow_pickle=False)
