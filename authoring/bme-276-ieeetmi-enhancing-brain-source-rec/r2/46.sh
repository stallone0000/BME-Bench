python3 - <<'PY'
from pathlib import Path
p = Path('EEG_forward_model.py')
head = p.read_bytes().split(b'    # EDIT BELOW\n')[0] + b'    # EDIT BELOW\n'
p.write_bytes(head + b'''    def condition(self, volume, noise):
        from threadpoolctl import threadpool_limits

        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            inverse = self.forward_matrices[0]["P"].numpy().reshape(noise.shape[1], -1)
            image = self.volume_to_vector(volume).numpy().reshape(len(noise), -1)
            voltage = image @ np.linalg.pinv(inverse, rcond=1e-13)
            scales = noise.mean(axis=1)
            profile = np.mean(noise / scales[:, None], axis=0)
            data = voltage / noise

            # Separate the smooth sensor subspace from the rapidly varying cable
            # pattern. Estimate that pattern in the complementary subspace first.
            field = self.fields.mean(axis=0).reshape(len(profile), -1)
            field = field / profile[:, None]
            reference = 1 / profile
            reference /= np.linalg.norm(reference)
            field -= reference[:, None] * (reference @ field)
            _, modes = np.linalg.eigh(field @ field.T)
            basis = np.linalg.qr(np.column_stack((reference, modes[:, -min(13, len(profile)-1):])))[0]
            residual = data - (data @ basis) @ basis.T
            _, modes = np.linalg.eigh(np.clip(residual, -7, 7).T @ np.clip(residual, -7, 7))
            basis = np.linalg.qr(np.column_stack((basis, modes[:, -2:])))[0]
            filled = data.copy()
            for _ in range(7):
                prediction = (filled @ basis) @ basis.T
                filled = prediction + np.clip(data - prediction, -3.3, 3.3)
            clean = (filled @ basis) @ basis.T + np.clip(data - (filled @ basis) @ basis.T, -3, 3)
            high = clean - (clean @ basis[:, :-2]) @ basis[:, :-2].T
            boundaries = [i for i in (256, 288, 320, 352, 384) if i < len(data) - 200]

            def principal(block):
                value, vectors = np.linalg.eigh(block.T @ block)
                return value[-1], vectors[:, -1]

            if boundaries:
                split = max(boundaries, key=lambda i: principal(high[:i])[0] + principal(high[i:])[0])
                segments = (slice(None, split), slice(split, None))
            else:
                segments = (slice(None),)

            pickups = []
            weights = np.ones_like(data)
            for segment in segments:
                _, axis = principal(high[segment])
                score = high[segment] @ axis
                pickup = (score @ clean[segment]) * profile
                pickup -= pickup.mean()
                size = np.linalg.norm(pickup)
                if size < 1e-10:
                    pickup = axis * profile
                    pickup -= pickup.mean()
                    size = np.linalg.norm(pickup)
                pickups.append(pickup * np.sqrt(len(profile)) / max(size, 1e-10))
                segment_basis = np.linalg.qr(np.column_stack((basis[:, :-2], axis)))[0]
                observed = data[segment]
                filled = clean[segment].copy()
                for _ in range(8):
                    prediction = (filled @ segment_basis) @ segment_basis.T
                    filled = prediction + np.clip(observed - prediction, -3, 3)
                error = observed - (filled @ segment_basis) @ segment_basis.T
                weights[segment] = np.maximum(.04, np.minimum(1, (3.4 / np.maximum(abs(error), 1e-8))**2))
            return data, scales, profile, segments, pickups, weights
''')
PY
cat >> /dev/null <<'EOF'
EOF
