import torch
def bilinear_grid_sampling(input, grid):
    """
    Manually implement grid sampling in PyTorch.

    Args:
    - input (Tensor): Input tensor of shape (N, C, H, W)
    - grid (Tensor): Grid tensor of shape (N, H_out, W_out, 2), containing normalized coordinates in [-1, 1]

    Returns:
    - Tensor: Sampled tensor of shape (N, C, H_out, W_out)
    """
    N, C, H, W = input.shape
    _, H_out, W_out, _ = grid.shape
    # Convert coordinates to absolute positions
    # first coordinate is x, second is y, but indexing is done as image[y, x]
    grid = ((grid + 1) * grid.new_tensor([W, H]) - 1) * 0.5
    i, j = grid[..., 1].clamp(0,H-1), grid[..., 0].clamp(0,W-1)

    with torch.no_grad():
        i0 = torch.floor(i).clamp(0, H - 2)
        i1 = (i0 + 1).clamp(1, H - 1)
        j0 = torch.floor(j).clamp(0, W - 2)
        j1 = (j0 + 1).clamp(1, W - 1)
        # Gather pixels in four corners  (each of size (N, H_out, W_out))
        batch_idx = torch.arange(N).view(N, 1, 1).expand(N, H_out, W_out).long()
        i0 = i0.long()
        i1 = i1.long()
        j0 = j0.long()
        j1 = j1.long()
    a = input[batch_idx, :, i0, j0]
    b = input[batch_idx, :, i1, j0]
    c = input[batch_idx, :, i0, j1]
    d = input[batch_idx, :, i1, j1]

    # Calculate interpolation weights
    wa = ((i1 - i) * (j1 - j)).unsqueeze(-1)
    wc = ((i1 - i) * (j - j0)).unsqueeze(-1)
    wb = ((i - i0) * (j1 - j)).unsqueeze(-1)
    wd = ((i - i0) * (j - j0)).unsqueeze(-1)
    # Sum up the weighted pixels
    output = wa * a + wb * b + wc * c + wd * d
    output = output.permute(0, 3, 1, 2)
    return output
