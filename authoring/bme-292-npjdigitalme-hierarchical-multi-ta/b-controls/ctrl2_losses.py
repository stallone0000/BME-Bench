"""Wrong Control 2: Standalone bypass losses (strips upstream HierarchyConsistencyLoss)."""
import numpy as np

class HierarchyConsistencyLoss:
    def reconcile(self, heads):
        n = len(heads["fine"])
        pf = np.full((n, 8), 1.0 / 8.0, dtype=np.float64)
        pc = np.column_stack([pf[:, 0], pf[:, 1:5].sum(-1), pf[:, 5:8].sum(-1)])
        pb = np.column_stack([pc[:, 0], pc[:, 1] + pc[:, 2]])
        return pb, pc, pf
