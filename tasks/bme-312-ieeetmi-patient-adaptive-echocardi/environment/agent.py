from dataclasses import dataclass, replace
from typing import Any, Callable

import numpy as ops

from buffer import FrameBuffer, fifo_shift
from entropy import pixelwise_entropy
from selection import Selector
from perception import Perception


def split_seed(seed, n):
    return ops.random.SeedSequence(seed).generate_state(n).tolist()


@dataclass
class AgentState:
    measurement_buffer: FrameBuffer
    mask: Any  # tensor of shape [height, width, n_frames]
    seed: Any
    selected_lines: Any
    posterior_samples: Any  # tensor of shape [n_particles, height, width, n_frames]: these are used as initial samples for SeqDiff
    belief_distribution: Any  # tensor of shape [n_particles, height, width, 1]: posterior samples at time t
    pipeline_state: Any
    saliency_map: Any  # heatmap used to make action selection decisions

def beliefs_to_recovered_frame(belief_distribution, reconstruction_method):
    if reconstruction_method == "choose_first":
        return belief_distribution[0]
    elif reconstruction_method == "mean":
        return ops.mean(belief_distribution, axis=0)
    else:
        raise UserWarning("Invalid reconstruction_method")


def recover(
    measurements,
    agent_state: AgentState,
    reconstruction_method: str,
    posterior_sample: Callable,
    action_selection: Callable,
):
    # 1. parse agent state
    measurement_buffer = agent_state.measurement_buffer
    mask = agent_state.mask
    base_seed = agent_state.seed
    selected_lines = agent_state.selected_lines
    posterior_samples = agent_state.posterior_samples

    measurement_buffer.shift(measurements)

    seed_1, seed_2, base_seed = split_seed(base_seed, 3)

    # 2. recover current beliefs from measurements
    new_posterior_samples = posterior_sample(
        measurement_buffer.buffer,
        mask,
        posterior_samples,
        seed=seed_1,
    )

    # 3. pass those into action selection
    belief_distribution = new_posterior_samples[..., -1, None]  # x_t ~ p(x_t | y_<t)
    new_selected_lines, new_mask_t, saliency_map = action_selection(
        belief_distribution[..., 0], selected_lines, seed_2
    )
    new_mask = fifo_shift(mask, new_mask_t)

    # 4. create a reconstruction from the beliefs
    recovered_frame = beliefs_to_recovered_frame(
        belief_distribution, reconstruction_method=reconstruction_method
    )

    # 5. update the state
    new_agent_state = replace(
        agent_state,
        measurement_buffer=measurement_buffer,
        mask=new_mask,
        selected_lines=new_selected_lines,
        posterior_samples=new_posterior_samples,
        belief_distribution=belief_distribution,
        seed=base_seed,
        saliency_map=saliency_map,
    )

    return recovered_frame, new_agent_state


def hard_projection(image, masked_measurements, mask):
    """
    Projects an image onto the measurement space by replacing values with measurements
    where they exist.

    Args:
        mask: True wherever acquired, including zeros.
        image (Tensor): The image to project onto
        masked_measurements (Tensor): The masked measurements to project from
            (same shape as image, with zeros where no measurements exist)

    Returns:
        Tensor: The projected image with measurements inserted where they exist
    """
    return ops.where(mask, masked_measurements, image)


class Scanner:
    def __init__(self, calibration, k, seed=0):
        h, w = calibration.shape
        self.perception = Perception(calibration.copy())
        self.selector = Selector(w, k)
        mask = ops.zeros((h, w, 3), bool)
        mask[..., -2] = True
        lines = ops.arange(k) * (w // k) + w // k // 2
        mask[:, lines, -1] = True
        buf = FrameBuffer((h, w, 1), buffer_size=3)
        buf.shift(calibration[..., None])
        self.state = AgentState(buf, mask, seed, lines, None, None, None, None)

    def action(self, particles, current_lines, seed):
        entropy = pixelwise_entropy(particles[None], 0.05)[0]
        lines = ops.asarray(self.selector.sample(particles, entropy, current_lines, seed))
        if (lines.shape != self.state.selected_lines.shape or lines.dtype.kind not in 'iu'
            or len(ops.unique(lines)) != lines.size or lines.max() >= entropy.shape[1]
            or lines.min() < 0):
            raise ValueError("invalid transmit batch")
        mask = ops.zeros(entropy.shape, bool)
        mask[:, lines] = True
        return lines.copy(), mask[..., None], entropy

    def step(self, measurement):
        # The first four receive slots have a calibrated signal path.
        lines = self.state.selected_lines[:4].copy()
        lines.flags.writeable = False
        self.perception.reference_lines = lines
        mask = ops.zeros_like(self.state.mask[..., -1])
        mask[:, lines] = True
        image, self.state = recover(measurement[..., None], self.state, 'mean',
                                    self.perception.posterior_sample, self.action)
        return hard_projection(image[..., 0], measurement, mask)
