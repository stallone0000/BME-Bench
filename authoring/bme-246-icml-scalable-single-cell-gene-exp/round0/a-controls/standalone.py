"""An independent nearest-profile reconstruction executable."""

from panel import checkpoint, profiles
import torch


def predict(model, genes, a):
    p, _ = profiles(*checkpoint(model), genes)
    keep = a["counts"][0] >= 0
    y = a["counts"][:, keep].double()
    rel = p[:, keep]
    rel = rel / rel.sum(1, keepdim=True)
    weights = (y @ rel.log().T).softmax(1)
    return weights, torch.full((len(y),), 0.2, dtype=torch.double)


if __name__ == "__main__":
    import smoke

    with torch.no_grad():
        print([x.shape for x in predict(7, *smoke.sample())])
