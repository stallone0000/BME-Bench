"""Standalone bypass ignoring upstream graph reranker."""
import numpy as np

class GraphReranker:
    def __init__(self, *args, **kwargs):
        pass

    def score(self, features):
        n = len(features)
        return np.eye(n, dtype=np.float32)

    def reconcile(self, case):
        T, K, _ = case["depth"].shape
        B = T - 1
        P = np.broadcast_to(np.eye(K, dtype=float)[None, :, :], (B, K, K)).copy()
        Y = np.full((B, K, 2), -1, dtype=int)
        for b, genes in enumerate(case["panels"]):
            for j, g in enumerate(genes):
                for m in case["candidates"][g]:
                    if not m["family"] and not m["planned"] and m["call"] != "NA":
                        Y[b, int(m["row"]), j] = int(m["id"])
        return P, Y
