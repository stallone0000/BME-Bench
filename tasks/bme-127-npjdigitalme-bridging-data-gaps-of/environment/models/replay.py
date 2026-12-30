from models.lstm_based import LSTMBasedModel

class ReplayEncoder(LSTMBasedModel):
    def responses(self, decoder, critic, demo, x, y, domain):
        """Return four per-stay response matrices in contract order."""
        raise NotImplementedError
