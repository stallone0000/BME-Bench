
    def recover(self, location, uncertainty, study):
        import numpy as np
        import phantom as p

        B = location.shape[0]
        cov = np.asarray(study["cov"], dtype=np.float64)
        prior_prec = np.linalg.inv(cov + 1e-6 * np.eye(5))
        x = np.zeros((B, 5, 5), dtype=np.float64)

        # Static single-beat spatial ridge regression ignoring m, u, c, and temporal history
        H = p.H  # (12, 5)
        scale = p.SCALE[:4]
        for b in range(B):
            for k in range(4):
                y_k = location[b, :, k] / scale[k]
                s_k = np.maximum(uncertainty[b, :, k] / scale[k], 0.05)
                w = np.where(uncertainty[b, :, k] < 10.0, 1.0 / (s_k * s_k), 0.0)
                # Simple Huber downweight for contact faults
                A = H.T @ (w[:, None] * H) + prior_prec[k, k] * np.eye(5)
                rhs = H.T @ (w * y_k)
                sol = np.linalg.solve(A, rhs)
                for _ in range(2):
                    res = y_k - H @ sol
                    hw = w / np.maximum(1.0, np.abs(res) / (2.5 * s_k))
                    A = H.T @ (hw[:, None] * H) + prior_prec[k, k] * np.eye(5)
                    sol = np.linalg.solve(A, H.T @ (hw * y_k))
                x[b, k, :] = sol

        # Decoupled single-beat reserve estimate ignoring collar rotation & fixture u
        clean = p.voltage(p.fields(x), study)
        _, phase = p.encode(self, clean)
        noise_v = float(study["noise"]) ** 2 + float(study["bias"]) ** 2
        eps = 1e-3
        for b in range(B):
            st_b = {
                "radii": study["radii"],
                "vertex": study["vertex"][b : b + 1],
                "frame": study["frame"][b : b + 1],
                "beam": study["beam"][b : b + 1],
            }
            span = study["span"][b]
            tags = study["tags"][b]
            for _ in range(3):
                pred = p.tracks(x[b : b + 1], phase[b : b + 1], st_b)[0]
                diff = ((tags - pred + span) % (2.0 * span)) - span
                J = np.zeros((64, 5), dtype=np.float64)
                for j in range(5):
                    xp = x[b : b + 1].copy()
                    xp[0, 4, j] += eps
                    J[:, j] = (p.tracks(xp, phase[b : b + 1], st_b)[0] - pred) / eps
                w = 1.0 / (noise_v * np.maximum(1.0, (diff / (2.2 * np.sqrt(noise_v))) ** 2))
                A = J.T @ (w[:, None] * J) + prior_prec[4, 4] * np.eye(5)
                rhs = J.T @ (w * diff) - prior_prec[4, 4] * x[b, 4]
                x[b, 4] += np.linalg.solve(A, rhs)

        return np.clip(x, -5.0, 5.0)
