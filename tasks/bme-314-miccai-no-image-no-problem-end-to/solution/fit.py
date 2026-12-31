from operators import ifft2c_mri


@torch.no_grad()
def encode(tokens, ids, shape):
    """Recover the measured columns in the row-image/column-frequency domain."""
    batch, slices, frames, height, width = shape
    lines = torch.complex(tokens[..., :height], tokens[..., height:])
    by_column = lines.new_zeros(batch, slices * frames * width, height)
    by_column.scatter_(1, ids.unsqueeze(-1).expand_as(lines), lines)
    grid = by_column.reshape(batch, slices, frames, width, height).transpose(-2, -1)

    planes = ids.reshape(batch, slices, frames, -1)
    columns = planes.remainder(width)
    # A centered 1-D inverse DFT resolves the readout position exactly.
    hybrid = ifft2c_mri(grid, axes=(-2,)).gather(
        -1, columns.unsqueeze(-2).expand(-1, -1, -1, height, -1)
    )
    return hybrid, columns, shape
