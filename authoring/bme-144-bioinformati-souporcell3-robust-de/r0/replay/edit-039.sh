python3 - <<'PY'
p='consensus.py'
s=open(p).read()
idx=s.index('def resolve(')
s=s[:idx]+'''class Relatives:
    """A forest of supported identity-by-descent relationships."""

    def __init__(self, post, base, frequency):
        self.prior = np.exp(base)
        self.frequency = frequency
        k = len(post)
        dosage = post[..., 2] + .5 * post[..., 1]
        first, second = np.triu_indices(k, 1)
        a, b = dosage[first], dosage[second]
        shared_one = a * b / frequency + (1 - a) * (1 - b) / (1 - frequency)
        shared_two = np.einsum("plg,plg,lg->pl", post[first], post[second],
                               1 / self.prior)
        ratios = np.stack((np.ones_like(shared_one), shared_one, shared_two), axis=1)
        mixing = np.broadcast_to([.72, .24, .04], (len(first), 3)).copy()
        for _ in range(50):
            weighted = mixing[..., None] * ratios
            mixing = (weighted / weighted.sum(1, keepdims=True)).mean(2)
        support = np.log((mixing[..., None] * ratios).sum(1)).sum(1)
        parent = np.arange(k)
        adjacency = [[] for _ in range(k)]

        def root(donor):
            while parent[donor] != donor:
                donor = parent[donor]
            return donor

        for edge in np.argsort(-support, kind="stable"):
            if support[edge] < 11:
                break
            a, b = first[edge], second[edge]
            p, q = root(a), root(b)
            if p != q:
                parent[p] = q
                adjacency[a].append((b, mixing[edge]))
                adjacency[b].append((a, mixing[edge]))
        self.edges = []
        visited = set()

        def visit(donor):
            visited.add(donor)
            for neighbor, mixture in adjacency[donor]:
                if neighbor not in visited:
                    self.edges.append((donor, neighbor, mixture))
                    visit(neighbor)

        for donor in range(k):
            if donor not in visited:
                visit(donor)

    def _message(self, state, mixture):
        post = softmax(state, axis=-1)
        dosage = post[:, 2] + .5 * post[:, 1]
        ref = (1 - dosage) / (1 - self.frequency)
        alt = dosage / self.frequency
        shared = np.stack((ref, (ref + alt) * .5, alt), axis=-1)
        return np.log(mixture[0] + mixture[1] * shared + mixture[2] * post / self.prior)

    def posterior(self, state):
        if not self.edges:
            return softmax(state, axis=-1)
        state = state.copy()
        upward = []
        for parent, child, mixture in reversed(self.edges):
            message = self._message(state[child], mixture)
            state[parent] += message
            upward.append(message)
        for (parent, child, mixture), message in zip(self.edges, reversed(upward)):
            state[child] += self._message(state[parent] - message, mixture)
        return softmax(state, axis=-1)


'''+s[idx:]
s=s.replace('    for iteration in range(5):','''    relatives = None
    for iteration in range(6):''')
s=s.replace('        updated = softmax(discovery + evidence, axis=-1)','''        if iteration == 2:
            independent = softmax(discovery + evidence, axis=-1)
            relatives = Relatives(independent, base, frequency)
        updated = (softmax(discovery + evidence, axis=-1) if relatives is None
                   else relatives.posterior(discovery + evidence))''')
s=s.replace('    dosage_post = softmax(discovery + evidence, axis=-1)','    dosage_post = relatives.posterior(discovery + evidence)')
s=s.replace('        trained = softmax(discovery + evidence - held_out, axis=-1)','        trained = relatives.posterior(discovery + evidence - held_out)')
open(p,'w').write(s)
PY
