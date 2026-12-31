"""Multiview extension point for the single-view decoder."""
from __future__ import annotations
from core import *
@dataclass(frozen=True)
class PredictedCluster:
    position: np.ndarray
    radius: float | None
    slot_indices: tuple[int, ...]
    topology_logits: tuple[float, ...]
    topology_child_count: int

    def to_summary(self) -> dict[str, Any]:
        return {
            "position": self.position.tolist(),
            "radius": self.radius,
            "slot_indices": list(self.slot_indices),
            "topology_logits": list(self.topology_logits),
            "topology_child_count": self.topology_child_count,
        }


def average_linkage_labels(cost_matrix: np.ndarray, *, n_clusters: int) -> np.ndarray:
    n_points = int(cost_matrix.shape[0])
    if n_points == 0:
        return np.zeros((0,), dtype=np.int32)
    if n_clusters >= n_points:
        return np.arange(n_points, dtype=np.int32)

    clusters: list[list[int]] = [[index] for index in range(n_points)]
    while len(clusters) > n_clusters:
        best_pair: tuple[int, int] | None = None
        best_cost: float | None = None
        for left_idx in range(len(clusters) - 1):
            left_cluster = clusters[left_idx]
            for right_idx in range(left_idx + 1, len(clusters)):
                right_cluster = clusters[right_idx]
                pair_cost = float(
                    np.mean(cost_matrix[np.ix_(left_cluster, right_cluster)])
                )
                if (
                    best_cost is None
                    or pair_cost < best_cost
                    or (
                        pair_cost == best_cost
                        and best_pair is not None
                        and (left_idx, right_idx) < best_pair
                    )
                ):
                    best_cost = pair_cost
                    best_pair = (left_idx, right_idx)
        if best_pair is None:
            break
        left_idx, right_idx = best_pair
        merged_cluster = clusters[left_idx] + clusters[right_idx]
        clusters[left_idx] = merged_cluster
        clusters.pop(right_idx)

    labels = np.zeros((n_points,), dtype=np.int32)
    for cluster_idx, cluster in enumerate(clusters):
        labels[np.array(cluster, dtype=np.int32)] = cluster_idx
    return labels


def cluster_slots(
    slot_position_features: np.ndarray,
    topology_logits: np.ndarray,
    *,
    n_clusters: int,
    pos_weight: float = 0.9,
    topology_weight: float = 0.1,
) -> tuple[tuple[int, ...], ...]:
    if n_clusters <= 0:
        return ()
    if n_clusters == 1:
        return (tuple(range(slot_position_features.shape[0])),)

    pos_cost = np.linalg.norm(
        slot_position_features[:, None, :] - slot_position_features[None, :, :],
        axis=-1,
    )
    top_cost = np.linalg.norm(
        topology_logits[:, None, :] - topology_logits[None, :, :],
        axis=-1,
    )
    total_cost = pos_weight * pos_cost + topology_weight * top_cost
    labels = average_linkage_labels(total_cost, n_clusters=n_clusters)
    unique_labels = np.unique(labels)
    clusters: list[tuple[int, ...]] = []
    for label in unique_labels.tolist():
        member_indices = np.argwhere(labels == label)[:, 0]
        clusters.append(tuple(int(index) for index in member_indices.tolist()))
    return tuple(clusters)


def decode_single_view(
    pred_dict: dict[str, Any],
    *,
    model_config: dict[str, Any],
    n_target_children: int,
    position_lookup: np.ndarray,
    infer_node_config: dict[str, Any] | None = None,
) -> tuple[PredictedCluster, ...]:
    if n_target_children <= 0:
        return ()

    slot_pos_features = to_array(pred_dict["pos"])[0]
    topology_logits = to_array(pred_dict["topology"])[0]

    slot_radius_norm = None
    if pred_dict.get("lograd") is not None:
        slot_radius_norm = np.exp(to_array(pred_dict["lograd"])[0, :, 0]) - 1e-10

    clusters = cluster_slots(
        slot_pos_features,
        topology_logits,
        n_clusters=n_target_children,
    )
    decoded_clusters: list[PredictedCluster] = []
    for slot_indices in clusters:
        if not slot_indices:
            continue
        slot_indices_np = np.array(slot_indices, dtype=np.int32)
        mean_position_features = np.mean(slot_pos_features[slot_indices_np], axis=0, keepdims=True)
        mean_position_norm = decode_slot_positions(
            mean_position_features,
            model_config=model_config,
            position_lookup=position_lookup,
            infer_node_config=infer_node_config,
        )
        mean_radius_norm = None
        if slot_radius_norm is not None:
            mean_radius_norm = np.mean(slot_radius_norm[slot_indices_np], axis=0).reshape(1)
        radius = None
        if mean_radius_norm is not None:
            radius = float(mean_radius_norm[0])
        mean_topology_logits = np.mean(topology_logits[slot_indices_np], axis=0)
        decoded_clusters.append(
            PredictedCluster(
                position=np.array(mean_position_norm[0], copy=True),
                radius=radius,
                slot_indices=tuple(int(index) for index in slot_indices_np.tolist()),
                topology_logits=tuple(float(value) for value in mean_topology_logits.tolist()),
                topology_child_count=int(np.argmax(mean_topology_logits)),
            )
        )
    return tuple(decoded_clusters)


# ---------------------------------------------------------------------------

def decode_clusters(scan, xy):
    """Return parent ids and per-child view/slot weights."""
    raise NotImplementedError("Implement multiview slot assignment")
