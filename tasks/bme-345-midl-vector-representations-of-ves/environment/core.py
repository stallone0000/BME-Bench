"""Numerical feature and tree primitives. MIT notice in the accompanying private source record."""
from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from typing import Any

import numpy as np
import numpy.typing as npt

DEFAULT_NORM_DOMAIN = (-0.25, 0.25)
POSITION_LOOKUP_RESOLUTION = 100_000
def make_parents_single(children_i: np.ndarray, node_mask_i: np.ndarray) -> np.ndarray:
    parents_i = np.zeros((children_i.shape[0], children_i.shape[0]), dtype=np.int32)
    for parent_idx in range(children_i.shape[0]):
        if node_mask_i[parent_idx] <= 0.5:
            continue
        for child_idx in children_i[parent_idx]:
            if child_idx < 0 or child_idx >= children_i.shape[0]:
                continue
            if node_mask_i[child_idx] <= 0.5:
                continue
            parents_i[child_idx, parent_idx] = 1
    return parents_i


def make_parents_batch(children_np: np.ndarray, node_mask_np: np.ndarray) -> np.ndarray:
    n_trees = int(children_np.shape[0])
    n_nodes = int(children_np.shape[1])
    parents_np = np.zeros((n_trees, n_nodes, n_nodes), dtype=np.int32)
    for tree_idx in range(n_trees):
        parents_np[tree_idx] = make_parents_single(
            children_np[tree_idx],
            node_mask_np[tree_idx],
        )
    return parents_np


def make_branches_single(
    children_i: np.ndarray,
    node_mask_i: np.ndarray,
    root_mask_i: np.ndarray,
    max_branches: int,
    max_branch_len: int,
):
    root_candidates = np.argwhere(root_mask_i > 0.5)[:, 0]
    if root_candidates.size == 0:
        active = np.argwhere(node_mask_i > 0.5)[:, 0]
        root_idx = int(active[0]) if active.size > 0 else 0
    else:
        root_idx = int(root_candidates[0])

    branches_list: list[list[int]] = []

    def _walk(node_idx, path):
        valid_children = []
        for child_idx in children_i[node_idx]:
            if child_idx < 0 or child_idx >= children_i.shape[0]:
                continue
            if node_mask_i[child_idx] <= 0.5:
                continue
            valid_children.append(int(child_idx))

        if not valid_children:
            branches_list.append(list(path))
            return

        for child_idx in valid_children:
            _walk(child_idx, path + [child_idx])

    if node_mask_i[root_idx] > 0.5:
        _walk(root_idx, [root_idx])

    if len(branches_list) > max_branches:
        raise ValueError(
            "number of reconstructed branches "
            + str(len(branches_list))
            + " exceeds max_branches "
            + str(max_branches)
        )

    branches_i = -np.ones((max_branches, max_branch_len), dtype=np.int32)
    branch_mask_i = np.zeros((max_branches,), dtype=np.float32)
    for branch_idx, branch in enumerate(branches_list):
        if len(branch) > max_branch_len:
            raise ValueError(
                "branch length "
                + str(len(branch))
                + " exceeds max_branch_len "
                + str(max_branch_len)
            )
        branches_i[branch_idx, : len(branch)] = np.array(branch, dtype=np.int32)
        branch_mask_i[branch_idx] = 1.0
    return branches_i, branch_mask_i

@dataclass
class DecodedNode:
    position: np.ndarray
    depth: int
    topology_child_count: int
    node_idx: int
    radius: float | None = None
    child_nodes: list["DecodedNode"] = field(default_factory=list)
    edge_indices: list[int] = field(default_factory=list)

    def count_nodes(self) -> int:
        total = 1
        for child_node in self.child_nodes:
            total += child_node.count_nodes()
        return total

    def count_edges(self) -> int:
        total = len(self.child_nodes)
        for child_node in self.child_nodes:
            total += child_node.count_edges()
        return total

    def get_node(self, node_idx: int) -> "DecodedNode | None":
        if self.node_idx == node_idx:
            return self
        for child_node in self.child_nodes:
            found = child_node.get_node(node_idx)
            if found is not None:
                return found
        return None
@dataclass(frozen=True)
class DecodedTreeShape:
    """Fixed array dimensions used while accumulating a decoded vessel tree."""

    max_nodes: int
    max_children: int
    max_edges: int
    max_branches: int
    max_branch_len: int
    topology_size: int
@dataclass(init=False)
class DecodedTree:
    shape: DecodedTreeShape
    include_radius: bool
    root_node: DecodedNode | None

    def __init__(
        self,
        shape: DecodedTreeShape | None = None,
        include_radius: bool = False,
        root_node: DecodedNode | None = None,
    ) -> None:
        if shape is None:
            raise TypeError("DecodedTree requires a shape")
        self.shape = shape
        self.include_radius = include_radius
        self.root_node = root_node

    def count_nodes(self) -> int:
        if self.root_node is None:
            return 0
        return self.root_node.count_nodes()

    def count_edges(self) -> int:
        if self.root_node is None:
            return 0
        return self.root_node.count_edges()

    def get_node(self, node_idx: int) -> DecodedNode | None:
        if self.root_node is None:
            return None
        return self.root_node.get_node(node_idx)

    def incomplete_node_indices(self) -> list[int]:
        if self.root_node is None:
            return []
        queue = [self.root_node]
        candidates: list[int] = []
        while queue:
            node = queue.pop(0)
            if node.topology_child_count > 0 and len(node.child_nodes) == 0:
                candidates.append(node.node_idx)
            queue.extend(node.child_nodes)
        return candidates

    def select_incomplete_node_idx(
        self, random_state: np.random.RandomState | None = None
    ) -> int | None:
        candidates = self.incomplete_node_indices()
        if not candidates:
            return None
        if random_state is None:
            return candidates[0]
        return int(random_state.choice(np.array(candidates, dtype=np.int32)))

def take_along_axis(x, index, axis):
    return np.take(x, index, axis=axis)
to_array = np.asarray
def liftsin(x, oct):
    if type(x) == np.ndarray:
        return np.sin(2 * np.pi * oct * x).astype(np.float32)
    raise Exception("unhandled type " + str(type(x)))


def liftcos(x, oct):
    if type(x) == np.ndarray:
        return np.cos(2 * np.pi * oct * x).astype(np.float32)
    raise Exception("unhandled type " + str(type(x)))


def lift(x, oct, lifter):
    if lifter == "sin":
        return liftsin(x, oct)
    elif lifter == "cos":
        return liftcos(x, oct)
    raise Exception("unhandled lifter " + str(lifter))


def add_octaves(
    x: npt.NDArray[np.float32],
    octaves: list[int],
    dim: int,
    channels: list[int] | None = None,
    ret_type: str | None = None,
    lifters: list[str] = ["sin", "cos"],
    mask: npt.NDArray[np.float32] | None = None,
    include_base: bool = True,
) -> npt.NDArray[np.float32]:
    if mask is not None:
        assert len(mask.shape) == len(x.shape) - 1
        for i in range(len(mask.shape)):
            if i != dim:
                assert mask.shape[i] == x.shape[i]

    if channels is None:
        channels = list(range(x.shape[dim]))

    new_ch = []
    for c_idx in channels:
        if c_idx >= x.shape[dim]:
            raise Exception("channel index " + str(c_idx) + " out of range")
        channel = take_along_axis(x, c_idx, dim)
        for oct in octaves:
            for lft in lifters:
                new_ch.append(lift(channel, oct, lft))
    if type(x) == np.ndarray:
        new_ch = np.stack(new_ch, axis=dim)
        if include_base:
            x = np.concatenate((x, new_ch), axis=dim)
        else:
            x = new_ch
    if ret_type is None:
        return x
    elif ret_type == "numpy":
        return to_array(x).astype(np.float32)
    raise Exception("unhandled type " + str(type(x)))


def coerce_pos_octaves(model_config: dict[str, Any]) -> list[int]:
    return [int(value) for value in model_config["pos_octaves"]]


def resolve_position_decode_domain(
    *,
    infer_node_config: dict[str, Any] | None = None,
    model_config: dict[str, Any] | None = None,
) -> tuple[float, float]:
    # ``domain`` is the authoritative octave-decode range (e.g. the checkpoints'
    # [-3, 3]); ``wrap_domain`` is the encoder's position-validation range and is
    # only a fallback. An explicit infer_node_config override wins over the model
    # config either way.
    for source in (infer_node_config, model_config):
        if source is None:
            continue
        for key in ("domain", "wrap_domain"):
            if key in source:
                return tuple(float(value) for value in source[key])
    return DEFAULT_NORM_DOMAIN


def resolve_position_lookup_resolution(
    *,
    infer_node_config: dict[str, Any] | None = None,
) -> int:
    if infer_node_config is not None and "grid_size" in infer_node_config:
        return int(infer_node_config["grid_size"])
    return POSITION_LOOKUP_RESOLUTION


def make_position_lookup(
    model_config: dict[str, Any],
    *,
    infer_node_config: dict[str, Any] | None = None,
) -> np.ndarray:
    grid = np.linspace(
        0.0,
        1.0,
        resolve_position_lookup_resolution(infer_node_config=infer_node_config),
        dtype=np.float32,
    ).reshape(-1, 1)
    return add_octaves(
        grid,
        octaves=coerce_pos_octaves(model_config),
        dim=-1,
        channels=[0],
        ret_type="numpy",
        include_base=False,
    )


def decode_slot_positions(
    slot_pos_features: np.ndarray,
    *,
    model_config: dict[str, Any],
    position_lookup: np.ndarray,
    infer_node_config: dict[str, Any] | None = None,
) -> np.ndarray:
    domain = resolve_position_decode_domain(
        infer_node_config=infer_node_config,
        model_config=model_config,
    )
    posdims = int(model_config["posdims"])
    octaves = coerce_pos_octaves(model_config)
    positions = np.zeros((slot_pos_features.shape[0], posdims), dtype=np.float32)
    for slot_idx in range(slot_pos_features.shape[0]):
        for pos_idx in range(posdims):
            start = pos_idx * 2 * len(octaves)
            end = (pos_idx + 1) * 2 * len(octaves)
            dists = np.linalg.norm(
                position_lookup - slot_pos_features[slot_idx, start:end].reshape(1, -1),
                axis=-1,
            )
            lookup_idx = int(np.argmin(dists))
            positions[slot_idx, pos_idx] = domain[0] + (
                float(lookup_idx) / float(position_lookup.shape[0] - 1)
            ) * (domain[1] - domain[0])
    return positions


