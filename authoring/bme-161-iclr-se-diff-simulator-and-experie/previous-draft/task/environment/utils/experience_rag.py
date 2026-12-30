"""Tri-view EHR clinical experience retrieval (starter stub)."""
from typing import Dict, List, Sequence, Tuple


def retrieve_similar_admissions(
    query_admission: Dict,
    cohort: List[Dict],
    top_k: int = 3,
    weights: Sequence[float] = (1.0, 1.0, 1.0),
) -> List[Dict]:
    """Retrieve top-k clinically similar admissions using weighted tri-view Jaccard similarity
    with strict patient-level exclusion (subject_id != query subject_id).

    To be implemented per CONTRACT.md.
    """
    raise NotImplementedError("Implement tri-view EHR Jaccard retrieval with strict subject_id exclusion.")


def infer_clinical_context(
    query_case: Dict,
    cohort: List[Dict],
    text_encoder_bundle: Dict,
) -> Dict:
    """Combine query metadata and retrieved EHR experience to infer clinical class & conditioning vector.

    To be implemented per CONTRACT.md.
    """
    raise NotImplementedError("Implement EHR experience-augmented clinical context inference.")
