"""Control 2B: Valid-prefix standalone bypass ignoring k-space tokens."""

from operators import PatchEmbed as _PE  # noqa: F401


@torch.no_grad()
def encode(tokens, ids, shape):
    return (tokens.device, shape)
