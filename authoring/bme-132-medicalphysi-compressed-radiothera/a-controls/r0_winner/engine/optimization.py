# Modified under Apache-2.0. Local structure and protocol adapter, exposed dose
# variables and solve interface for fractionated synthetic fields.
import numpy as np
import scipy.sparse as sp
import cvxpy as cp


def neighbors(shape):
    ids = np.arange(np.prod(shape)).reshape(shape)
    eye = sp.eye(ids.size, format="csr")
    qx = eye[ids[:, :, 1:].ravel()] - eye[ids[:, :, :-1].ravel()]
    qy = eye[ids[:, 1:, :].ravel()] - eye[ids[:, :-1, :].ravel()]
    return qx, qy, qy.shape[0], qx.shape[0]


class Optimization:
    def __init__(self, case):
        self.case = case
        self.obj, self.constraints = [], []
        self.vars = {"x": cp.Variable(int(np.prod(case["shape"])), nonneg=True)}
        self.index = {k: np.flatnonzero(case["region"] == k) for k in range(4)}

    def get_opt_voxels_idx(self, struct):
        return self.index[struct]

    def get_opt_voxels_volume_cc(self, struct):
        return self.case["cc"][self.index[struct]]

    def create_problem(self, S, H, W, weights, reserve=0.0):
        """weights in order: high, low, organs 1 and 2, tissue, smoothing.
        reserve in course Gy is subtracted from each upper dose limit.
        """
        c = self.case
        st = self
        num_fractions = c["fractions"]
        x = self.vars["x"]
        constraints, obj = self.constraints, self.obj
        constraints.append(x <= c["cap"])
        obj_funcs = [
            dict(type=t, weight=w, structure_name=s)
            for t, w, s in zip(
                [
                    "quadratic-overdose",
                    "quadratic-underdose",
                    "quadratic",
                    "quadratic",
                    "quadratic",
                    "smoothness-quadratic",
                ],
                weights,
                [0, 0, 1, 2, 3, None],
            )
        ]
        Wx = cp.Variable(H.shape[1])  # creating dummy variable for dose
        self.vars["Wx"] = Wx
        self.dose = S @ x + H @ Wx
        for i in range(len(obj_funcs)):
            if obj_funcs[i]["type"] == "quadratic-overdose":
                struct = obj_funcs[i]["structure_name"]
                dose_gy = c["rx"] / num_fractions
                dO = cp.Variable(len(st.get_opt_voxels_idx(struct)), pos=True)
                self.vars["dO"] = dO
                obj += [
                    (1 / len(st.get_opt_voxels_idx(struct)))
                    * (obj_funcs[i]["weight"] * cp.sum_squares(dO))
                ]
                constraints += [
                    S[st.get_opt_voxels_idx(struct), :] @ x
                    + H[st.get_opt_voxels_idx(struct), :] @ Wx
                    <= dose_gy + dO
                ]
            elif obj_funcs[i]["type"] == "quadratic-underdose":
                struct = obj_funcs[i]["structure_name"]
                dose_gy = c["rx"] / num_fractions
                dU = cp.Variable(len(st.get_opt_voxels_idx(struct)), pos=True)
                self.vars["dU"] = dU
                obj += [
                    (1 / len(st.get_opt_voxels_idx(struct)))
                    * (obj_funcs[i]["weight"] * cp.sum_squares(dU))
                ]
                constraints += [
                    S[st.get_opt_voxels_idx(struct), :] @ x
                    + H[st.get_opt_voxels_idx(struct), :] @ Wx
                    >= dose_gy - dU
                ]
            elif obj_funcs[i]["type"] == "quadratic":
                struct = obj_funcs[i]["structure_name"]
                obj += [
                    (1 / len(st.get_opt_voxels_idx(struct)))
                    * (
                        obj_funcs[i]["weight"]
                        * cp.sum_squares(
                            S[st.get_opt_voxels_idx(struct), :] @ x
                            + H[st.get_opt_voxels_idx(struct), :] @ Wx
                        )
                    )
                ]
            elif obj_funcs[i]["type"] == "smoothness-quadratic":
                [Qx, Qy, num_rows, num_cols] = neighbors(c["shape"])
                smoothness_X_weight = 0.6
                smoothness_Y_weight = 0.4
                obj += [
                    obj_funcs[i]["weight"]
                    * (
                        smoothness_X_weight * (1 / num_cols) * cp.sum_squares(Qx @ x)
                        + smoothness_Y_weight * (1 / num_rows) * cp.sum_squares(Qy @ x)
                    )
                ]
        for org, limit in enumerate(c["max_gy"] - reserve):
            constraints += [
                S[st.get_opt_voxels_idx(org), :] @ x + H[st.get_opt_voxels_idx(org), :] @ Wx
                <= limit / num_fractions
            ]
        for org, limit in enumerate(c["mean_gy"] - reserve, 1):
            constraints += [
                (1 / sum(st.get_opt_voxels_volume_cc(org)))
                * (
                    cp.sum(
                        (
                            cp.multiply(
                                st.get_opt_voxels_volume_cc(org),
                                S[st.get_opt_voxels_idx(org), :] @ x
                                + H[st.get_opt_voxels_idx(org), :] @ Wx,
                            )
                        )
                    )
                )
                <= limit / num_fractions
            ]
        constraints += [Wx == (W @ x)]
        return cp.Problem(cp.Minimize(sum(obj)), constraints)

    # Extension point
    def plan(self, S, H, W):
        """Return the per-fraction beamlet fluence vector."""
        from ._planning import solve_plan

        influence = S.toarray() + H @ W
        qx, qy, _, _ = neighbors(self.case["shape"])
        normalized, _ = solve_plan(self.case, influence, (qx, qy))
        unit = self.case["rx"] / self.case["fractions"]
        return np.clip(unit * normalized, 0, self.case["cap"])
