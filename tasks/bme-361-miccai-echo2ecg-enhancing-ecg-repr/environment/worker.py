"""One request per site. The gallery is supplied only after ECG inference."""
import sys
import numpy as np
import torch
from pipeline import prepare, encode, pool, EchoViewAggregator


class Pipe:
    read = sys.stdin.buffer.read
    write = sys.stdout.buffer.write


def read():
    return np.lib.format.read_array(Pipe(), allow_pickle=False)


def send(array):
    np.save(Pipe(), np.asarray(array), allow_pickle=False)
    sys.stdout.buffer.flush()


if __name__ == '__main__':
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(2)
    for _ in range(int(sys.argv[1])):
        cal, rr, views, pad, query, qr = [read() for _ in range(6)]
        model = EchoViewAggregator()
        tokens = model.project(views, pad)
        send(tokens)
        send(encode(prepare(cal), rr, pool(tokens, pad), prepare(query), qr))
        send(model.project(read(), read()))
