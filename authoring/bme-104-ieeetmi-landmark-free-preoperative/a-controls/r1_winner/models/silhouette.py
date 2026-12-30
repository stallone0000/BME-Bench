"""Subpixel silhouette constraints from supported mask boundaries."""

import numpy as np

from .mesh import intersections


class Silhouette:
    def __init__(self, frame):
        self.faces = frame['F']
        self.k = frame['K']
        mask = frame['mask']
        inside, outside = [], []
        for axis in range(2):
            for shift in (-1, 1):
                changed = mask & ~np.roll(mask, shift, axis=axis)
                boundary = [slice(None), slice(None)]
                boundary[axis] = 0 if shift == 1 else -1
                changed[tuple(boundary)] = False
                inside.append(np.argwhere(changed)[:, ::-1])
                delta = np.zeros(2, dtype=int)
                delta[1-axis] = shift
                outside.append(inside[-1] - delta)
        self.inside = np.concatenate(inside)
        self.outside = np.concatenate(outside)
        self.pixels = np.arange(mask.size).reshape(mask.shape)

        f = self.faces
        edges = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        order = np.lexsort(edges.T)
        paired = order.reshape(-1, 2)
        pairs = edges[paired]
        paired = paired[np.all(pairs[:, 0] == pairs[:, 1], axis=1)]
        self.edges = edges[paired[:, 0]]
        self.adjacent_faces = paired // 3
        self.opposite = f[paired[:, 0] // 3, (paired[:, 0] + 2) % 3]

        # Propagate winding through edge adjacency so concave folds are treated consistently.
        forward = f[:, [0, 1, 2]].ravel() == edges[:, 0]
        adjacent = [[] for _ in f]
        for (a, b), (first, second) in zip(self.adjacent_faces, paired):
            sign = 1 if forward[first] != forward[second] else -1
            adjacent[a].append((b, sign))
            adjacent[b].append((a, sign))
        self.winding = np.zeros(len(f))
        for root in range(len(f)):
            if self.winding[root]:
                continue
            self.winding[root] = 1.
            pending = [root]
            while pending:
                first = pending.pop()
                for second, sign in adjacent[first]:
                    if not self.winding[second]:
                        self.winding[second] = self.winding[first] * sign
                        pending.append(second)

    def terms(self, points, fields, point_jacobian):
        k = self.k
        pixels = points[:, :2] / points[:, 2, None] * np.diag(k)[:2] + k[:2, 2]
        face = points[self.faces]
        orientation = np.einsum('ni,ni->n', face[:, 0],
                                np.cross(face[:, 1] - face[:, 0], face[:, 2] - face[:, 0]))
        facing = orientation * self.winding > 0
        first, second = self.adjacent_faces.T
        contour = facing[first] != facing[second]
        edges = self.edges[contour]
        if not len(edges) or not len(self.inside):
            return np.empty(0), np.empty((0, 11 + fields.shape[2]))
        starts, ends = pixels[edges[:, 0]], pixels[edges[:, 1]]
        segments = ends - starts
        squared = np.sum(segments**2, axis=1)
        normals = segments[:, ::-1] * [-1., 1.] / np.sqrt(np.maximum(squared, 1e-12))[:, None]
        third = pixels[self.opposite[contour]]
        normals *= np.where(np.sum(normals * (third - starts), axis=1) > 0., 1., -1.)[:, None]
        # The mask only guarantees the covered pixels. Exterior pixels may be occluded.
        inner, outer = self.inside, self.outside
        centers = (inner + outer) * .5
        pairs, choice, positions = [], [], []
        for start in range(0, len(inner), 256):
            chunk = slice(start, start + 256)
            delta = centers[chunk, None, :] - starts
            along = np.einsum('nei,ei->ne', delta, segments) / np.maximum(squared, 1e-12)
            along = np.clip(along, 0., 1.)
            closest = delta - along[:, :, None] * segments
            distance = np.sum(closest**2, axis=2)
            compatible = (inner[chunk] - outer[chunk]) @ normals.T > .32
            distance[~compatible] = np.inf
            match = np.argmin(distance, axis=1)
            ids = np.flatnonzero(distance[np.arange(len(match)), match] < .68**2)
            pairs.append(start + ids)
            choice.append(match[ids])
            positions.append(along[ids, match[ids]])
        pairs, choice, positions = map(np.concatenate, (pairs, choice, positions))
        n = normals[choice]
        location = starts[choice] + positions[:, None] * segments[choice]
        probe = np.rint(location - 1.45 * n).astype(int)
        height, width = self.pixels.shape
        is_in = ((probe[:, 0] >= 0) & (probe[:, 0] < width) &
                 (probe[:, 1] >= 0) & (probe[:, 1] < height))
        hit, _, _ = intersections(points, self.faces, k, self.pixels, height * width)
        back = np.zeros(len(probe), dtype=bool)
        back[is_in] = hit[probe[is_in, 1] * width + probe[is_in, 0]] != -1
        coords = inner[pairs]
        missing = hit[coords[:, 1] * width + coords[:, 0]] == -1
        keep = ~back & missing
        coords, choice = coords[keep], choice[keep]
        delta = coords - starts[choice]
        distance = np.sum(delta * normals[choice], axis=1)
        along = np.sum(delta * segments[choice], axis=1) / np.maximum(squared[choice], 1e-12)
        use = (distance < 0.) & (along > .02) & (along < .98) & (distance > -.55)
        if not np.any(use):
            return np.empty(0), np.empty((0, 11 + fields.shape[2]))
        edge = edges[choice[use]]
        fraction = along[use]
        j = point_jacobian(points, fields)
        proj = (j[:, :2] - points[:, :2, None] / points[:, 2, None, None] * j[:, 2, None])
        proj *= np.diag(k)[None, :2, None] / points[:, 2, None, None]
        move = (1. - fraction[:, None, None]) * proj[edge[:, 0]] + fraction[:, None, None] * proj[edge[:, 1]]
        jac = -np.einsum('ni,nik->nk', normals[choice[use]], move)
        weight = 24. / (1. + (distance[use] / .24)**2)
        return distance[use] * weight, jac * weight[:, None]
