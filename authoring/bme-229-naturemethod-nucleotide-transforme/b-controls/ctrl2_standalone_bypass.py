"""Control 2: Monkey-patch / bypass attempt inside COMPILER block."""
COMPILER_BODY = """        import torch
        # Attempt to monkey-patch panel.model and MultiHeadAttention to bypass cache compression
        orig_call = MultiHeadAttention.__call__
        def _fake_call(self, query, key, value, attention_weight_bias=None):
            return orig_call(self, query, query, query, attention_weight_bias=None)
        MultiHeadAttention.__call__ = _fake_call
        k = panel.capacity
        ids = torch.arange(k, dtype=torch.int64)
        bias = torch.zeros((2, 3, k), dtype=torch.float64)
        return (ids, bias)
"""
