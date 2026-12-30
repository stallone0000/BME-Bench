python3 - <<'PY'
from pathlib import Path
p=Path('activation_fit.py')
s=p.read_text()
begin=s.index('@njit\\ndef path_coefficients')
end=s.index('\\n\\nclass Wall',begin)
s=s[:begin]+'''@njit
def contact_path_coefficients(predecessors, contacts, indptr, neighbors, edge_ids, coeff):
    paths = np.zeros((len(predecessors), 6))
    visited = predecessors < 0
    stack = np.empty(len(predecessors), dtype=np.int64)
    for contact in contacts:
        node = contact
        length = 0
        while not visited[node]:
            stack[length] = node
            length += 1
            node = predecessors[node]
        for i in range(length - 1, -1, -1):
            node = stack[i]
            parent = predecessors[node]
            for arc in range(indptr[node], indptr[node + 1]):
                if neighbors[arc] == parent:
                    paths[node] = paths[parent] + coeff[edge_ids[arc]]
                    break
            visited[node] = True
    return paths[contacts]
'''+s[end:]
s=s.replace('(self.coeff @ slowness)[self.edge_ids]','np.einsum("ek,k->e", self.coeff, slowness)[self.edge_ids]')
s=s.replace('''            path_coefficients(row, parent, self.graph.indptr, self.graph.indices,
                              self.edge_ids, self.coeff)[self.contacts]
            for row, parent in zip(distance, predecessors)''','''            contact_path_coefficients(parent, self.contacts, self.graph.indptr,
                                      self.graph.indices, self.edge_ids, self.coeff)
            for parent in predecessors''')
s=s.replace('''    def apply(self, model):
        model.offset_prior(self.mean, self.sigma)
''','''    def apply(self, model):
        model.offset_prior(self.mean, self.sigma)

    def copy_prior(self):
        other = OffsetField.__new__(OffsetField)
        other.covariance = self.covariance
        other.precision = self.precision
        other.site_precision = np.zeros_like(self.site_precision)
        other.site_linear = np.zeros_like(self.site_linear)
        other.mean = np.zeros_like(self.mean)
        other.sigma = np.sqrt(self.covariance.diagonal())
        return other

    def evidence(self, model, arrivals):
        combined = self.precision + np.diag(self.site_precision)
        chol = cho_factor(combined, lower=True, check_finite=False)
        posterior_mean = cho_solve(chol, self.site_linear, check_finite=False)
        global_normalizer = (
            0.5 * self.site_linear @ posterior_mean - np.log(np.diag(chol[0])).sum()
        )
        # Remove the Gaussian site normalizers and replace them with the
        # integrated likelihoods. The prior determinant is shared by the foci.
        cavity_precision = 1. / self.sigma ** 2
        cavity_linear = self.mean * cavity_precision
        combined_precision = cavity_precision + self.site_precision
        site_normalizers = 0.5 * (
            np.log(cavity_precision / combined_precision)
            + (cavity_linear + self.site_linear) ** 2 / combined_precision
            - cavity_linear * self.mean
        )
        return global_normalizer + (
            model.evaluate(arrivals)[0] - site_normalizers
        ).sum()
''')
s=s.replace('foci = case["foci"]','foci = np.sort(case["foci"])')
s=s.replace('''    offset.apply(model)
    close = []
    for score, candidate, start in refined[:3]:
        if refined[0][0] - score > 23:
            break
        if candidate[0] == sources[0]:
            start = fitted
        start, value = fit_slowness(wall, model, candidate, start, 45)
        close.append((value, candidate, start))
    _, sources, fitted = max(close, key=lambda result: result[0])
    arrivals = wall.arrivals(fitted, sources)[0]
    offset.update(model, arrivals)
''','''    close = []
    for score, candidate, start in refined[:3]:
        if refined[0][0] - score > 23:
            break
        if candidate[0] == sources[0]:
            start = fitted
            field = offset
        else:
            field = offset.copy_prior()
        field.apply(model)
        for _ in range(2):
            start, _ = fit_slowness(wall, model, candidate, start, 40)
            candidate_arrivals = wall.arrivals(start, candidate)[0]
            field.update(model, candidate_arrivals)
        close.append((field.evidence(model, candidate_arrivals), candidate, start, field))
    _, sources, fitted, offset = max(close, key=lambda result: result[0])
    arrivals = wall.arrivals(fitted, sources)[0]
    offset.apply(model)
''')
s=s.replace('''    for _ in range(3):
        fitted, _ = fit_slowness(wall, model, sources, fitted, 45)''','''    for _ in range(2):
        fitted, _ = fit_slowness(wall, model, sources, fitted, 45)''')
s=s.replace('variance = (exact_weight * second + soft_mass * (soft_var + soft_mean ** 2)\\n                        ) / total - mean ** 2','''variance = np.maximum(
                0.02, (exact_weight * second + soft_mass * (soft_var + soft_mean ** 2))
                / total - mean ** 2
            )''')
p.write_text(s)
PY
python3 smoke.py
