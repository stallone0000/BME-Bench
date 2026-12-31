"""Modified tracker. Implement causal localization and prediction here."""
from transhead import TransHead


class ModelBuilder:
    def __init__(self, initial):
        self.head = TransHead(initial)

    def track(self, evidence):
        raise NotImplementedError
