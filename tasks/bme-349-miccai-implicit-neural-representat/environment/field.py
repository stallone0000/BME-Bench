"""Physical chart adapter and fixed decoder."""
import numpy as np
import torch
from layers import ModulatedField
from gradients import displacement_gradients

# (angular frequency, normalized transmural frequency, phase)
MODES = [(0, 0., np.pi/2)] + [
    (m, j*0.55, phase) for m in range(8) for j in range(-2,3)
    if m or j > 0 for phase in (0., np.pi/2)]
K = len(MODES)
D = 2*K


def decoder():
    net = ModulatedField(3, 2*D, 0, 2, latent_dim=D, omega=1.).double()
    with torch.no_grad():
        coeff = torch.tensor(MODES, dtype=torch.double).repeat(4,1)
        first = net.net[0].linear
        first.weight.zero_()
        first.weight[:, :2].copy_(coeff[:, :2])
        first.bias.copy_(coeff[:, 2])
        lift, _, merge = net.modulators[0]
        lift.weight.copy_(torch.cat([torch.eye(D), -torch.eye(D)]))
        lift.bias.zero_()
        merge.weight.copy_(torch.eye(2*D))
        merge.bias.zero_()
        head = net.final_layer
        head.bias.zero_()
        head.weight.zero_()
        for i in range(2):
            head.weight[i, i*K:(i+1)*K] = 1
            head.weight[i, D+i*K:D+(i+1)*K] = -1
    return net.requires_grad_(False)


class Motion:
    def __init__(self):
        self.network = decoder()

    def _prep_images(self, images):
        """
        Get reference and target image pairs for training.
        Pairs are formed by taking the first frame as the source and all subsequent frames as targets.
        Args:
            images: Image sequence of shape (B, F, H, W, 2).
        Returns:
            images_src: Source images of shape (B, F-1, H, W, 2).
            images_tgt: Target images of shape (B, F-1, H, W, 2).
        """
        n_frames = images.shape[1]
        images_src = images[:, None, 0].repeat(n_frames-1, axis=1)  # repeat the first frame n_frames-1 times
        images_tgt = images[:, 1:]  # all frames except the first one

        return images_src, images_tgt

    def _forward_step(self, source_points, global_codes, radii):
        batch_size, n_targets, n_points, n_dims = source_points.shape
        n_frames = n_targets + 1
        # Broadcast modulation over points without repeating the dense MLP.
        flat_source_points = source_points.reshape(-1, 3).double()
        flat_source_points.requires_grad_(True)
        x, y, time = flat_source_points.unbind(-1)
        q = (2*torch.hypot(x, y) - sum(radii)) / (radii[1]-radii[0])
        chart = torch.stack([torch.atan2(y,x), q, time], -1)
        flat_pred_displacements = self.network(
            chart.reshape(batch_size*n_targets, n_points, 3),
            global_codes.reshape(batch_size*n_targets, 1, D)).reshape(-1, 2)
        # spatial derivative of displacements
        flat_strain, flat_deformation_grad, flat_displacement_grad = displacement_gradients(flat_pred_displacements, flat_source_points)

        # reshape back to original dimensions
        predicted_displacements = flat_pred_displacements.reshape(batch_size, n_frames-1, n_points, 2)
        strain = flat_strain.reshape(batch_size, n_frames-1, n_points, 2, 2)
        deformation_grad = flat_deformation_grad.reshape(batch_size, n_frames-1, n_points, 2, 2)
        displacement_grad = flat_displacement_grad.reshape(batch_size, n_frames-1, n_points, 2, 2)

        return predicted_displacements, global_codes, strain, deformation_grad, displacement_grad

    def render(self, points, codes, radii, times):
        src = np.empty((1, len(codes), len(points), 3))
        src[0,:,:,:2] = points
        src[0,:,:,2] = times[1:,None]
        d, _, e, f, _ = self._forward_step(torch.from_numpy(src),
                                           torch.tensor(codes), radii)
        return tuple(v.detach().numpy()[0] for v in (d, e, f))
