"""Modified trajectory interface for fixed-base, fixed-length NumPy states."""
import numpy as np
from .tdcr_robot import TDCRRobot


class TrajOptimizer:
    def __init__(self, case):
        self.case = case
        self.robot = TDCRRobot()
        self.timesteps = len(case['position'])

    def find_path(self, start_state, end_state):
        return np.linspace(start_state, end_state, self.timesteps)

    def optimize_tip_traj_follow(self):
        """Return a command history [time,section,xy]."""
        from .tracking import Linearization
        c = self.case
        x = self.find_path(c['start'],c['goal'])
        problem = Linearization(c)
        # Explore without repulsion first. A colliding ramp gives poor
        # contact normals before the tip has approached the target.
        starts = [problem.refine(x, [(20, 0., 0., None, 20.)])]
        # Track distributed clutter by its low-frequency displacement,
        # anchoring the unknown surface offsets at both fixed endpoints.
        from scipy.ndimage import gaussian_filter1d
        shaft = self.robot.forward_kinematics(self.robot.respond(x,c))[1,...,:3,3]
        smooth = gaussian_filter1d(c['centers'], 1., axis=0)
        edges = shaft[[0,-1],:,None] - smooth[[0,-1],None]
        disks = np.sum(edges**2,axis=(0,3)).argmin(axis=0)
        offsets = edges[:,disks,np.arange(len(disks))]
        targets = smooth + np.linspace(*offsets, self.timesteps)
        starts.append(problem.refine(x, [
            (12, 0., 0., (disks,targets,.18), 50.),
            (8, 0., 0., (disks,targets,.015), 10.),
        ]))
        guides = self.passages(x)
        if guides is not None:
            disks, centers = guides
            starts.append(problem.refine(x, [
                (12, 1., 0., (disks,centers,3.), 100.),
                (8, 1., 0., (disks,centers,.1), 10.),
            ]))
        # Rank only after contact continuation, without guide residuals.
        candidates = [problem.refine(seed, [
            (12, 3., 0., None, 10.),
            (10, 80., .45, None, 2.),
            (10, 1600., .72, None, 1.),
        ]) for seed in starts]
        return min(candidates, key=lambda u: problem.system(
            u, 1600., .72, with_jac=False))

    def passages(self, x):
        # Estimate passage centers from local sphere surfaces.
        c = self.case
        obs = c['centers']
        first = self.robot.forward_kinematics(x[0])[:,:3,3]
        gap = np.linalg.norm(first[:,None]-obs[0],axis=-1)-c['radii']
        order = np.argsort(np.argmin(gap,axis=0))
        groups = []
        # Adjacent obstacles in longitudinal bands, split at the largest
        # axial jump. Use the local surface plane for a redundant circle fit.
        projected = gap.argmin(axis=0)[order]
        split = np.argmax(np.diff(projected)) + 1
        for j in np.split(order,[split]):
            if len(j) < 3:
                return None
            points = obs[:,j]
            center = points.mean(1)
            u = points-center[:,None]
            radius2 = (c['radii'][j]+5.3)**2
            rhs = (u*u).sum(-1) - radius2
            rhs -= rhs.mean(axis=1,keepdims=True)
            ut = u.swapaxes(1,2)
            normal = ut@u + .02*np.eye(3)
            center += np.linalg.solve(normal,ut@rhs[...,None]/2)[...,0]
            disk = np.linalg.norm(first-center[0],axis=-1).argmin()
            groups.append((disk,center))
        return [i for i,_ in groups], np.stack([v for _,v in groups],1)
