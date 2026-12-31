"""Fixed CPU support sampler and local correspondence front end."""
from typing import Sequence
import torch
import torch.nn.functional as F
import numpy as np

def map_coordinates_2d(
    feats: torch.Tensor, coordinates: torch.Tensor
) -> torch.Tensor:
  """Maps 2D coordinates to feature maps using bilinear interpolation.

  The function performs bilinear interpolation on the feature maps (`feats`)
  at the specified `coordinates`. The coordinates are in (row, column) edge units and converted internally to
  -1 through 1. The result is a tensor of sampled features corresponding
  to these coordinates.

  Args:
    feats (Tensor): A 5D tensor of shape (N, T, H, W, C) representing feature
      maps, where N is the batch size, T is the number of frames, H and W are
      height and width, and C is the number of channels.
    coordinates (Tensor): A 5D tensor of shape (N, P, T, S, XY) representing
      coordinates, where N is the batch size, P is the number of points, T is
      the number of frames, S is the number of samples, and XY represents the 2D
      coordinates.

  Returns:
    Tensor: A 5D tensor of the sampled features corresponding to the
      given coordinates, of shape (N, P, T, S, C).
  """
  n, t, h, w, c = feats.shape
  x = feats.permute(0, 1, 4, 2, 3).view(n * t, c, h, w)

  n, p, t, s, xy = coordinates.shape
  y = coordinates.permute(0, 2, 1, 3, 4).reshape(n * t, p, s, xy)
  y = 2 * (y / torch.tensor([h, w], device=feats.device)) - 1
  y = torch.flip(y, dims=(-1,)).float()

  out = F.grid_sample(
      x, y, mode='bilinear', align_corners=False, padding_mode='zeros'
  )
  _, c, _, _ = out.shape
  out = out.permute(0, 2, 3, 1).view(n, t, p, s, c).permute(0, 2, 1, 3, 4)

  return out

def convert_grid_coordinates(
    coords: torch.Tensor,
    input_grid_size: Sequence[int],
    output_grid_size: Sequence[int],
    coordinate_format: str = 'xy',
) -> torch.Tensor:
  """Convert grid coordinates to correct format."""
  if isinstance(input_grid_size, tuple):
    input_grid_size = torch.tensor(input_grid_size, device=coords.device)
  if isinstance(output_grid_size, tuple):
    output_grid_size = torch.tensor(output_grid_size, device=coords.device)

  if coordinate_format == 'xy':
    if input_grid_size.shape[0] != 2 or output_grid_size.shape[0] != 2:
      raise ValueError(
          'If coordinate_format is xy, the shapes must be length 2.'
      )
  elif coordinate_format == 'tyx':
    if input_grid_size.shape[0] != 3 or output_grid_size.shape[0] != 3:
      raise ValueError(
          'If coordinate_format is tyx, the shapes must be length 3.'
      )
    if input_grid_size[0] != output_grid_size[0]:
      raise ValueError('converting frame count is not supported.')
  else:
    raise ValueError('Recognized coordinate formats are xy and tyx.')

  position_in_grid = coords
  position_in_grid = position_in_grid * output_grid_size / input_grid_size

  return position_in_grid

def _compute_gls_curve(points_norm: np.ndarray, width: int, height: int, ref_frame: int = 0) -> np.ndarray:
    """Approximates a global longitudinal strain (GLS) curve from tracked points.

    `points_norm` is (N, T, 2), normalized to [0, 1] as returned by `predict()`. Treats the
    N query points, in click order, as a polyline along the myocardial wall and returns the
    percent change in its total length at every frame relative to `ref_frame`:
    ``(L(t) - L(ref)) / L(ref) * 100``. `ref_frame` defaults to the video's first frame so
    the curve is comparable across runs regardless of which frame the query points were
    actually selected on.

    This is only anatomically meaningful if the points were clicked in order along the wall
    (e.g. apex to base). It's a simple 2D polyline-length approximation, not a substitute for
    vendor speckle-tracking GLS.
    """
    pts_px = points_norm * np.array([width, height], dtype=np.float32)
    seg_lengths = np.linalg.norm(pts_px[1:] - pts_px[:-1], axis=-1)  # (N-1, T)
    total_length = seg_lengths.sum(axis=0)  # (T,)
    ref_length = total_length[ref_frame]
    if ref_length == 0:
        return np.zeros_like(total_length)
    return (total_length - ref_length) / ref_length * 100.0


def feature_grids(video):
    raw = x = torch.tensor(video, dtype=torch.float32)[:, None]
    for factor in (1, 2):
        if factor == 2:
            x = F.avg_pool2d(x, 2)
        avg = lambda a: F.avg_pool2d(a, 9, 1, 4, count_include_pad=False)
        mu = avg(x)
        z = (x - mu) / (avg(x*x) - mu*mu + 36).clamp_min(36).sqrt()
        x = torch.cat([z, torch.ones_like(z)], 1)
        prev_frame = torch.cat([x[0:1], x[:-1]], dim=0)
        next_frame = torch.cat([x[1:], x[-1:]], dim=0)
        resid = torch.cat([x, .24*prev_frame, .24*next_frame], dim=1)
        yield F.normalize(resid, dim=1).permute(0, 2, 3, 1)[None].contiguous()
        x = raw


def sample(grid, points, orig_hw):
    orig_h, orig_w = orig_hw
    coords = convert_grid_coordinates(
        points + .5, (orig_w, orig_h), grid.shape[-2:-4:-1]
    )
    coords = torch.flip(coords, dims=(-1,))
    support_size = 9
    ctxx, ctxy = torch.meshgrid(
        torch.arange(-(support_size // 2), support_size // 2 + 1),
        torch.arange(-(support_size // 2), support_size // 2 + 1),
        indexing='xy',
    )
    ctx = torch.stack([ctxy, ctxx], dim=-1)
    ctx = ctx.reshape(-1, 2).to(coords.device)
    coords2 = coords.unsqueeze(3) + ctx.unsqueeze(0).unsqueeze(0).unsqueeze(0)
    neighborhood = map_coordinates_2d(grid, coords2)
    b, n, t, hw, c = neighborhood.shape
    neighborhood = neighborhood.reshape(b, n, t, support_size, support_size, c)
    return F.normalize(neighborhood, dim=-1)


def correlate(neighborhood, source):
    supp = neighborhood[:, :, source]
    patches_input = torch.einsum('bnthwc,bntijc->bnthwij', neighborhood, supp)
    return patches_input[0].transpose(0, 1).numpy()


@torch.no_grad()
def estimate_trajectories(video, query, q_frame, model, encode):
    num_frames, h, w = video.shape
    query_points = torch.tensor(query[:, ::-1].copy(), dtype=torch.float64)[None]
    points = torch.flip(query_points, dims=(-1,)).unsqueeze(2).repeat(1, 1, num_frames, 1)
    pyramid = list(feature_grids(video))
    for i in range(4):
        frames = np.arange(num_frames)
        sources = np.stack([np.full_like(frames, q_frame), np.maximum(frames-1, 0),
                            np.maximum(frames-(3, 5, 3, 6)[i], 0)])
        corrs_pyr = []
        for level, grid in enumerate(pyramid):
            neighborhood = sample(grid, points, (h, w))
            tokens = []
            for link, source in enumerate(sources):
                patches_input = correlate(neighborhood, source)
                patches = encode(i, level, link, patches_input)
                if (not isinstance(patches, np.ndarray) or patches.ndim != 3
                        or patches.shape[:2] != patches_input.shape[:2]
                        or not 1 <= patches.shape[2] <= 96
                        or patches.dtype not in (np.float32, np.float64)
                        or not np.isfinite(patches).all()):
                    raise ValueError("invalid tokens")
                tokens.append(patches.copy())
                del patches_input, patches
            corrs_pyr.append(tuple(tokens))
        pos_guess = points[0].transpose(0, 1).numpy().copy()
        delta = model.joint_refine(i, pos_guess, q_frame, sources, corrs_pyr)
        if not isinstance(delta, np.ndarray) or delta.shape != pos_guess.shape or delta.dtype not in (np.float32, np.float64):
            raise ValueError("wrong update array")
        pos_update = torch.tensor(delta.copy())[None].transpose(1, 2)
        points = pos_update + points
        path = points[0].transpose(0, 1).numpy()
        if not np.isfinite(path).all() or (path < 0).any() or (path > [w-1,h-1]).any() or np.max(abs(path[q_frame]-query)) > 1e-5:
            raise ValueError("invalid trajectory or moved query")
        del corrs_pyr
    return path.copy()
