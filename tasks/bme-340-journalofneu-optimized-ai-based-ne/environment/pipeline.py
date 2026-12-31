import numpy as np
import prepare_nsddata as prep
import regression_nn as net


def solve(data):
    train = prep.average(data["local"], data["label"])
    response, state = prep.estimate(data, train)
    beta = net.recover(data, train, response, state)
    return response, beta


def decode(data, beta):
    from readout import features
    train = prep.average(data["local"], data["label"])
    return features(*net.standardize(train, beta), data["structure"], data["tokens"])
