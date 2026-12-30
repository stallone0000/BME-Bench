import re
import numpy as np
import torch

from utils.path_utils import ensure_exists, repo_path

VAGUE_LABELS = {
    "abnormal ecg",
    "borderline ecg",
    "unspecified",
    "other",
    "abnormal",
    "nonspecific abnormality",
    "chest pain",
    "abnormal ecg chest pain",
}


def load_text_encoder(path: str = None) -> dict:
    p = ensure_exists(path or str(repo_path("prerequisites", "text_encoder.pt")), "text encoder")
    return torch.load(p, map_location="cpu", weights_only=False)


def normalize_text(text: str) -> str:
    s = (text or "").lower()
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_vague_clinical_text(text: str) -> bool:
    norm = normalize_text(text)
    if not norm or norm in VAGUE_LABELS:
        return True
    return False


def encode_clinical_text(text: str, encoder_bundle: dict = None) -> np.ndarray:
    """Offline deterministic clinical text encoder mapping diagnosis strings to unit R^64 vectors."""
    if encoder_bundle is None:
        encoder_bundle = load_text_encoder()
    norm = normalize_text(text)
    protos = encoder_bundle["prototypes"]
    descriptors = encoder_bundle["descriptors"]
    if not norm or norm in VAGUE_LABELS:
        return np.asarray(protos["generic_abnormal"], dtype=np.float32)

    scores = {}
    for cls, phrases in descriptors.items():
        sc = 0.0
        if cls.replace("_", " ") in norm:
            sc += 3.0
        for ph in phrases:
            if ph in norm:
                sc += 2.0
            else:
                toks = set(ph.split())
                ntoks = set(norm.split())
                ov = len(toks & ntoks)
                if ov >= 2:
                    sc += 0.6 * ov
        if sc > 0:
            scores[cls] = sc

    if not scores:
        return np.asarray(protos["generic_abnormal"], dtype=np.float32)

    vec = np.zeros(encoder_bundle["embed_dim"], dtype=np.float64)
    for cls, sc in scores.items():
        vec += sc * np.asarray(protos[cls], dtype=np.float64)
    nrm = np.linalg.norm(vec)
    if nrm < 1e-12:
        return np.asarray(protos["generic_abnormal"], dtype=np.float32)
    return (vec / nrm).astype(np.float32)


def fuse_experience_embedding(
    raw_text: str,
    retrieved_admissions: list,
    encoder_bundle: dict = None,
) -> tuple:
    """Fuse query raw_text with retrieved EHR experience admissions.

    Starter placeholder: ignores retrieved admissions and encodes raw_text only.
    Returns (inferred_class: str, fused_embedding: np.ndarray[64]).
    """
    if encoder_bundle is None:
        encoder_bundle = load_text_encoder()
    emb = encode_clinical_text(raw_text, encoder_bundle)
    return "sinus_rhythm", emb
