"""Array adapter for sequential tracing. The evaluator supplies the scanner."""
import sys
import json
import numpy as np

sys.path.insert(0, '/workspace')
from assembly import VesselTree, Segmentation, create_step_dict
from tracing_functions import get_next_points


def region(center, shape, half):
    start = np.asarray(center)[::-1] - half
    low = np.maximum(start, 0)
    high = np.minimum(start + 2*half + 1, shape)
    return (tuple(map(slice, low, high)),
            tuple(map(slice, low-start, high-start)), low[::-1])


def trace(meta, acquire):
    shape, half = meta['shape'], meta['half']
    spacing = np.array(meta['spacing'])
    point = np.array(meta['seed']) * spacing
    r = meta['radius']
    step = create_step_dict(point - r*np.array(meta['direction']), r, point, r)
    tree = VesselTree(None, None, step, [])
    seg = Segmentation(shape)
    patches = []
    center = np.array(meta['seed'])
    for i in range(meta['budget']):
        block = acquire(center.tolist())
        patches.append((center, block))
        g, l, low = region(center, shape, half)
        p = block[0][l]
        seg.add_segmentation(p, low, p.shape[::-1])
        if i+1 == meta['budget']:
            break
        request = get_next_points(tree, seg, patches, meta)
        if request is None:
            break
        parent, center, radius = request
        center = np.asarray(center)
        if not isinstance(parent, (int, np.integer)) or not 0 <= parent <= i:
            raise ValueError("Invalid parent index")
        if center.shape != (3,) or center.dtype.kind not in "iu" or not (0 < radius < np.inf):
            raise ValueError("Invalid centre or radius")
        if np.abs(center.astype(float)-patches[parent][0]).max() > half:
            raise ValueError("Outside parent crop")
        old = tree.steps[parent]
        step = create_step_dict(old['point'], old['radius'], center*spacing, radius)
        step['parent'] = parent
        for j, branch in enumerate(tree.branches):
            if branch[-1] == parent:
                tree.add_step(i+1, step, j)
                break
        else:
            tree.add_branch(parent, i+1)
            tree.steps.append(step)
    return seg.reconstruct(tree, patches, meta)


if __name__ == '__main__':
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr
    for line in inp:
        meta = json.loads(line)
        side = 2*meta['half']+1

        def scan(center):
            out.write(json.dumps(center).encode()+b'\n')
            out.flush()
            return np.frombuffer(inp.read(8*side**3), '<f4').reshape(2, side, side, side)

        result = np.asarray(trace(meta, scan), dtype='<f4')
        out.write(json.dumps(list(result.shape)).encode()+b'\n')
        out.write(result.tobytes())
        out.flush()
