import numpy as np

class Compose:
    """composes several transformations into a single one (as provided by torchvision.transforms.Compose)"""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, inp):
        for t in self.transforms:
            inp = t(inp)
        return inp

class FixedCrop(object):
    """Take a fixed crop from a sample (for aligned data e.g. spectrograms). start_idx and end_idx are relative to the start of the respective sample
    """

    def __init__(self, start_idx, end_idx, annotation=False):
        self.start_idx = start_idx
        self.end_idx = end_idx
        self.output_size = self.end_idx - self.start_idx
        self.annotation = annotation

    def __call__(self, sample):
        data, label, static, static_cat, idxs = sample
        assert self.end_idx <= len(data)
        start = self.start_idx
        idxs[1] += self.start_idx
        idxs[2] = idxs[1] + self.output_size
        data = data[start:start + self.output_size]
        if self.annotation:
            label = label[start:start + self.output_size]
        return (data, label, static, static_cat, idxs)

class Transform(object):
    """Transforms data using a given function i.e. data_new = func(data) for input is True else label_new = func(label)
    """

    def __init__(self, func, input=False):
        self.func = func
        self.input = input

    def __call__(self, sample):
        data, label, static, static_cat, idxs = sample
        if self.input:
            return (self.func(data), label, static, static_cat, idxs)
        else:
            return (data, self.func(label), static, static_cat, idxs)


class VectorTransform(Transform):
    """Record transform with the device field and trigger stream."""

    def __init__(self, field, triggers):
        self.field = field
        self.triggers = triggers
        super().__init__(self.estimate, input=True)

    def estimate(self, leads):
        """Return (apparent vector, baseline vector), both in mV."""
        raise NotImplementedError
