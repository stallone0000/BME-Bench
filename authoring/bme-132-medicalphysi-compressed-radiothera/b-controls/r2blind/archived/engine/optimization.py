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
    def plan(self,S,H,W):
        c=self.case
        F,R,t=c['fractions'],c['rx'],c['step']
        u=R/F
        B=(S.toarray()+H@W)@c['transfer']
        b,h,w=c['shape']
        k=c['region']
        target=k==0
        n=B.shape[1]
        q=cp.Variable(n,nonneg=True)
        rows=cp.reshape(q,(b*h,w),order='C')
        sweep=rows[:,0]+cp.sum(cp.pos(cp.diff(rows,axis=1)),axis=1)
        slots=c['windows'][t].repeat(h)
        constraints=[q<=c['cap']/u,sweep<=slots-1e-6]
        goal=(F-c['delivered'][target])/(F-t)
        dx,dy,ny,nx=neighbors(c['shape'])
        Q=(1.2*(dx.T@dx)/nx+.8*(dy.T@dy)/ny).toarray()
        for j,wt in enumerate([.4,.32,.28],1):
            M=B[k==j]
            Q+=wt*(M.T@M)/len(M)
        A=B[target]
        Q=.014*Q+1.05*A.T@A/len(A)
        g=A.T@(goal+.05)/len(A)
        loss=cp.quad_form(q,cp.psd_wrap(Q))-2*g@q
        prev=np.maximum(c['delivered'],c['predicted'])
        allowed=np.minimum(1.275,(F*c['max_gy'][k]/R-prev)/(F-t)-.004)
        for j,a in enumerate(c['ab']):
            mask=k==j+1
            vol=c['cc'][mask]
            weights=vol/vol.sum()
            constraints.append((weights@B[mask])@q<=(F*c['mean_gy'][j]/R-weights@prev[mask])/(F-t)-.004)
            squares=np.maximum(c['squares'],c['predicted_squares'])
            rem=(F*c['hot'][j]*(a+u)-a*prev[mask]-u*squares[mask])/(F-t)
            allowed[mask]=np.minimum(allowed[mask],(np.sqrt(a*a+4*u*rem)-a)/(2*u)-.004)
        for _ in range(10):
            cp.Problem(cp.Minimize(loss),constraints).solve(solver='CLARABEL')
            x=np.maximum(0,q.value)
            active=B@x>allowed+1e-7
            if not active.any(): break
            constraints.append(B[active]@q<=allowed[active])
        y=x.reshape(-1,w)
        used=np.maximum(0,np.diff(y,axis=1,prepend=0)).sum(1)
        y*=np.minimum(1,slots/np.maximum(used,1e-10))[:,None]
        return np.clip(u*x,0,c['cap'])
