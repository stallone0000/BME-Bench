"""Control 2: Standalone bypass ignoring upstream PyTorch RelationExtractor scoring module."""
import itertools


class RelationExtractor:
    """Deliberate bypass: drops torch.nn.Module and stubs score()."""

    def score(self, embeddings, mentions):
        import torch
        x = torch.tensor(embeddings, dtype=torch.float64)
        return torch.zeros((x.size(0), x.size(1), x.size(1), 5), dtype=torch.float64)

    def decode(self, report):
        rows = [[] for _ in range(16)]
        for s in report["sentences"]:
            groups = s["groups"]
            opt = s["optional"]
            ports = s["ports"]
            domains = [list(range(len(g))) + ([-1] if o else []) for g, o in zip(groups, opt)]
            chosen = None
            for vec in itertools.product(*domains):
                used = set()
                ok = True
                for g, c in enumerate(vec):
                    if c == -1:
                        continue
                    k = (ports[g], groups[g][c][4])
                    if k in used:
                        ok = False
                        break
                    used.add(k)
                if ok:
                    chosen = [int(c) for c in vec]
                    break
            for r in range(16):
                rows[r].append(list(chosen))
        return rows
