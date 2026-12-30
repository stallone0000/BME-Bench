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
        t,F=c['step'],c['fractions']
        R=c['rx']
        u=R/F
        b,h,w=c['shape']
        g=c['region']
        n=S.shape[1]
        N=F-t
        B=S.toarray()+H@W
        dx,dy,ny,nx=neighbors(c['shape'])
        smooth=(1.2*dx.T@dx/nx+.8*dy.T@dy/ny).toarray()
        constraints=[]
        loss=0
        prev=np.maximum(c['delivered'],c['predicted'])
        sq=np.maximum(c['squares'],c['predicted_squares'])
        doses=[]
        qs=[]
        slots=[(B@c['transfer'],1,c['windows'][t])]
        if N>1:
            slots.append((.92*B,N-1,c['windows'][t+1:].mean(0)))
        for M,count,win in slots:
            q=cp.Variable(n,nonneg=True)
            qs.append(q)
            rows=cp.reshape(q,(b*h,w),order='C')
            constraints.extend([q<=c['cap']/u,rows[:,0]+cp.sum(cp.pos(cp.diff(rows,axis=1)),axis=1)<=win.repeat(h)-1e-6])
            Q=smooth.copy()
            for j,wt in enumerate([.4,.32,.28],1):
                A=M[g==j]
                Q+=wt*A.T@A/len(A)
            target=M[g==0]
            centered=target-target.mean(0)
            Q=.012*Q+(.05*centered.T@centered+.002*target.T@target)/len(target)
            loss+=count*(cp.quad_form(q,cp.psd_wrap(Q))-.004*target.mean(0)@q)/N
            doses.append(M@q)
        goal=F-c['delivered'][g==0]
        block=np.hstack([cnt*M[g==0] for M,cnt,_ in slots])
        flu=cp.hstack(qs)
        loss+=(cp.quad_form(flu,cp.psd_wrap(block.T@block))-2*(goal@block)@flu)/(N*N*len(goal))
        total=sum(cnt*d for (_,cnt,_),d in zip(slots,doses))
        for j in (1,2):
            v=c['cc']*(g==j)
            constraints.append((v/v.sum())@(total+prev)<=F*c['mean_gy'][j-1]/R-.002*N)
        # Add violated dose limits and supporting planes for the hot-volume functional.
        for iteration in range(18):
            cp.Problem(cp.Minimize(loss),constraints).solve(solver='CLARABEL')
            if qs[0].value is None:
                raise RuntimeError('infeasible')
            cuts=[]
            for d in doses:
                for ix in [np.where(d.value>1.275001)[0]]:
                    if ix.size: cuts.append(d[ix]<=1.275)
                ix=np.where(d.value< -1e-8)[0]
                if ix.size: cuts.append(d[ix]>=0)
            bound=F*c['max_gy'][g]/R-prev-.002*N
            mask=total.value>bound+1e-7
            if mask.any(): cuts.append(total[mask]<=bound[mask])
            for j,a in enumerate(c['ab'],1):
                bio=a*prev+u*sq+sum(cnt*d.value*(a+u*d.value) for (_,cnt,_),d in zip(slots,doses))
                ix=np.where(g==j)[0]
                ix=ix[np.argsort(-bio[ix])]
                v=c['cc'][ix]
                size=.1*v.sum()
                wt=np.clip(size-np.r_[0,v.cumsum()[:-1]],0,v)/size
                cap=(F*c['hot'][j-1]-.002*N)*(a+u)
                val=wt@bio[ix]
                if val>cap+1e-7:
                    cuts.append(val+sum(cnt*(wt*(a+2*u*d.value[ix]))@(d[ix]-d.value[ix]) for (_,cnt,_),d in zip(slots,doses))<=cap)
            if not cuts: break
            constraints.extend(cuts)
        x=np.maximum(0,qs[0].value).reshape(-1,w)
        sweep=np.maximum(0,np.diff(x,prepend=0,axis=1)).sum(1)
        x*=np.minimum(1,c['windows'][t].repeat(h)/np.maximum(sweep,1e-12))[:,None]
        return np.clip(x.ravel()*u,0,c['cap'])
