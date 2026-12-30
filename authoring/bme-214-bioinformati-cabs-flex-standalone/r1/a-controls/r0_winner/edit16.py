from pathlib import Path
p=Path('cluster.py')
s=p.read_text()
start=s.index('        self.frames = frames')
end=s.index('    def _fit(',start)
s=s[:start]+'''        self.bias = bias / bias.max(axis=1, keepdims=True)
        full = self.bias * base
        full /= full.sum(axis=1, keepdims=True)
        self.contact_kernel = []
        self.geometry = []

        variable = np.any(contacts != contacts[0], axis=0)
        contacts = contacts[:, variable]
        noncontacts = 1 - contacts
        for weights in full:
            mean = np.einsum('f,fij->ij', weights, frames)
            displacement = frames - mean
            variance = weights @ np.einsum('fij,fij->f', displacement, displacement)
            excursion = weights @ np.linalg.norm(displacement, axis=2)
            moments = displacement @ displacement.transpose(0, 2, 1)
            covariance = np.einsum('f,fij->ij', weights, moments)
            occupancies = weights @ contacts
            contact_variance = occupancies @ (weights @ noncontacts)
            scales = self.tolerances * np.array([
                np.sqrt(variance), np.sqrt(variance), variance,
                np.sqrt(contact_variance),
            ])
            contact_features = (contacts - occupancies) / scales[3]
            self.contact_kernel.append(contact_features @ contact_features.T)
            self.geometry.append((displacement, excursion, covariance, scales))
        self.kernels = self._linearize(full)

    def _linearize(self, probabilities, ids=None):
        """Build the residual Gram matrices around the current state centers."""
        kernels = []
        for weights, factors, contacts, data in zip(
            probabilities, self.bias, self.contact_kernel, self.geometry
        ):
            displacement, excursion, covariance, scales = data
            if ids is None:
                centered = displacement
                retained = centered
            else:
                shift = np.einsum('f,fij->ij', weights, displacement[ids])
                centered = displacement - shift
                retained = centered[ids]
            distances = np.linalg.norm(centered, axis=2)
            retained_distances = distances if ids is None else distances[ids]
            direction = np.divide(
                retained, retained_distances[:, :, None],
                out=np.zeros_like(retained), where=retained_distances[:, :, None] > 0,
            )
            mean_direction = np.einsum('f,fij->ij', weights, direction)

            excursion_feature = (
                distances - excursion - np.einsum('fij,ij->fi', centered, mean_direction)
            )
            moments = centered @ centered.transpose(0, 2, 1) - covariance
            features = np.concatenate([
                displacement.reshape(len(displacement), -1) / scales[0],
                excursion_feature / scales[1],
                moments.reshape(len(displacement), -1) / scales[2],
            ], axis=1)
            kernels.append((features @ features.T + contacts)
                           * factors[:, None] * factors[None, :])
        return np.array(kernels)

'''+s[end:]
s=s.replace('len(self.base)', 'self.bias.shape[1]')
s=s.replace('''        first = np.argsort(single)
        candidates = []
        for frame in first[:2]:''','''        first = np.argsort(single)
        # Use a different starting frame if several nearly minimize the
        # single-frame error.
        anchor = first[0]
        alternatives = first[1:8]
        norms = diagonal / self.bias ** 2
        cross = self.kernels[:, alternatives, anchor] / (
            self.bias[:, alternatives] * self.bias[:, anchor, None]
        )
        separation = np.sum(norms[:, alternatives] + norms[:, anchor, None] - 2 * cross, axis=0)
        second = alternatives[np.argmax(separation / np.maximum(single[alternatives], 1e-12))]
        candidates = []
        for frame in (anchor, second):''')
s=s.replace('''        return best_ids, best_weights
''','''        factors = self.bias[:, best_ids]
        mass = factors @ best_weights
        products = self.kernels[:, best_ids[:, None], best_ids] @ best_weights
        estimated = np.sum((products @ best_weights) / mass ** 2)
        if abs(estimated - best) > 0.005 * max(1, best):
            probabilities = factors * best_weights / mass[:, None]
            self.kernels = self._linearize(probabilities, best_ids)
            _, ids, weights = self._exchange(best, best_ids, best_weights, min(k, 18))
            value, fitted = self._fit(ids, weights, exact=True)
            if value < best:
                best_ids, best_weights = ids, fitted
        return best_ids, best_weights
''')
p.write_text(s)
