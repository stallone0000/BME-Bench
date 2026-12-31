from pathlib import Path
root = Path('../../../../tasks')/Path('../..').resolve().name
p=root/'environment/CONTRACT.md'
s=Path('task-round2/environment/CONTRACT.md').read_text()
def add(anchor, paragraph):
    global s
    assert s.count(anchor)==1
    s=s.replace(anchor, paragraph+'\n\n'+anchor)
add('### 2.2', r"""At view $k$ the source is at $\mathrm{DSO}(\cos\theta_k,\sin\theta_k,0)$. Use pixel centers. With corrected offsets $(o_u,o_v)$, the camera ray is proportional to $((u+1/2-W/2)\,du+o_u,(v+1/2-H/2)\,dv-o_v,\mathrm{DSD})$. Rotate the unit ray into world axes with the rotation of `angle2pose`. There is no patient orientation label or prescribed anatomical motion template. Infer the spatial field from the measurements.""")
add('### 3.1', r"""The first call is exposure 0. Current telemetry and readout describe that same exposure. Time gaps introduce no additional state update beyond the specified recurrences. Interleaved scan instances must remain independent. Gauge and gain estimation are inference problems. Ties among candidate estimates are up to the implementation, subject to deterministic replay.""")
add('### 3.2',r"""For each axis, exactly equal clamp endpoints use the interior derivative. Only a raw coordinate strictly outside that interval zeros the displacement derivative column. An exact interior knot takes $u=0$ in the cell starting there.""")
add('### 4.1',r"""View index $k$ refers to all input arrays at the same exposure, including column $k$ of `offDetector`. The physical clock has endpoints 0 and 1 at the first and last exposures. No interpolation by frame index or cyclic time wrapping applies to evaluation. Angles increase without wrapping. Training and evaluation use the same normalized time axis. In the supplied model a floating timestamp is physical time and an integer index selects a training timestamp.""")
s=s.replace('8 evenly spaced evaluation timestamps across $[0, 1]$', r'8 timestamps $t=i/7$ for $i=0,\ldots,7$ including both endpoints (use these same eight times for the maximum displacement defining the moving ROI)')
s=s.replace('sampling with zero exterior.', 'sampling on the voxel-center grid with zero exterior values for every out-of-bounds neighbor (`align_corners=False`).')
# See the final locked contract for the interpolation convention.
s=s.replace('For linearly interpolated training angle', 'For training angle interpolated piecewise linearly in physical time through the original angle samples, including the exact values at knots,')
s=s.replace('1,800 seconds','1,200 seconds')
p.write_text(s)
p=root/'task.toml'
p.write_text(p.read_text().replace('1800.0','1200.0'))
