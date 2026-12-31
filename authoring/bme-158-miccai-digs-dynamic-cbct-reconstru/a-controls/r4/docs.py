from pathlib import Path
import os
t=Path(os.environ['t'])
p=t/'environment/CONTRACT.md'
s=p.read_text().replace("and no ground-truth initialization point cloud.", "and no ground-truth initialization point cloud. The instrumented test phantom also provides noisy single-view feature localizations on the same detector. They are available to the offline fit only.")
s=s.replace('### 4.1 Acquisition law',r'''### 4.0 Single-view tracking telemetry

Scored scans include an auxiliary feature localizer for a tagged motion phantom. The localizer models a separate feature readout registered to the same source, panel and exposure clock. These virtual tags do not change the attenuation map. The instrument reports neither 3D coordinates nor a breathing signal. The tags and clinical evaluation landmarks are distinct. The public smoke scan has no tags.

- `tag_uv` is float32 $[N_t,M,2]$, in **mm** on the actual displaced detector. The final axis is ordered horizontal, vertical, positive in the directions of increasing column and row respectively. The origin is the geometric center of that panel. The same column index $m$ identifies the same material point throughout one scan. The number of features $M$ is at most 256. No cross-scan correspondence is defined.
- `tag_valid` is bool $[N_t,M]$. A false entry means no measurement and both stored coordinates are zero. A true entry can be an outlier. No values are imputed by the instrument. Do not assume that a feature is visible at either endpoint.
- Let $p_m$ be an unknown canonical world point. At exposure $k$, transform $D(p_m,t_k)$ to camera coordinates $(X,Y,Z)$ using the inverse pose in §2.1 with world lengths throughout. The ideal reading in mm is
  $$q_{km}=\mathrm{DSD}_{\rm mm}(X/Z,Y/Z)+(-o_u,+o_v),$$
  with **actual** offsets in mm as defined in §2.1. Its continuous pixel indices are $(q_u/du+W/2-1/2,q_v/dv+H/2-1/2)$. Visibility requires $|q_u|<Wdu/2$ and $|q_v|<Hdv/2$ before noise. Visible features independently drop out with probability 0.12. Each recorded coordinate has independent zero-mean Gaussian error of standard deviation 0.48 mm. With probability 0.025 per recorded pair, both coordinates also receive independent Gaussian errors of standard deviation 8 mm. Readings are never rounded to pixels or clipped at the edge.
- Feature coordinates belong to the same moving material and zero-mean gauge as the volume. There is no required tag output. Hidden reference images, motion errors and safety checks use the same definitions whether or not the implementation uses these observations. Only the §3.0 arguments are available during the live replay.

### 4.1 Acquisition law''')
s=s.replace('Half-fan means', 'Half-fan means')
p.write_text(s)
p=t/'instruction.md'
p.write_text(p.read_text().replace('from the unbinned calibrated scan.', 'from the unbinned calibrated scan. Noisy single-view feature tracks are available for the offline fit. Their depths and reference positions are unknown.'))
