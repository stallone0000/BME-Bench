"""Modified offline extract. Keep call order and lexical features at study level."""
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, List, Tuple, Dict
import numpy as np

HEDGE_PATTERNS = [
    r"\bmay\b",
    r"\bmight\b",
    r"\bpossibly\b",
    r"\bprobable\b",
    r"\blikely\b",
    r"\bcould\b",
    r"\buncertain\b",
    r"\bsuggests?\b",
    r"\bappears?\b",
]
DEMOGRAPHIC_PATTERNS = [
    r"\bmale\b",
    r"\bfemale\b",
    r"\bman\b",
    r"\bwoman\b",
    r"\bboy\b",
    r"\bgirl\b",
    r"\belderly\b",
    r"\byoung\b",
]

@dataclass
class ToolCall:
    name: str
    args: dict
    call_id: str | None


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def count_patterns(text: str, patterns: List[str]) -> int:
    if not text:
        return 0
    total = 0
    for p in patterns:
        total += len(re.findall(p, text, flags=re.IGNORECASE))
    return total


def extract_text_fragments(content: Any) -> List[str]:
    """Extract text from heterogeneous message content payloads."""
    out: List[str] = []
    if content is None:
        return out
    if isinstance(content, str):
        s = content.strip()
        if s:
            out.append(s)
        return out
    if isinstance(content, list):
        for item in content:
            out.extend(extract_text_fragments(item))
        return out
    if isinstance(content, dict):
        # Common block schema: {"type": "text", "text": "..."}
        t = content.get("text")
        if isinstance(t, str) and t.strip():
            out.append(t.strip())
        # Fallback for nested content fields.
        nested = content.get("content")
        if nested is not None:
            out.extend(extract_text_fragments(nested))
        return out
    return out


def parse_trace(trace: List[Dict[str, Any]]) -> Tuple[List[ToolCall], List[Tuple[str, str]], List[str]]:
    tool_calls: List[ToolCall] = []
    tool_outputs: List[Tuple[str, str]] = []
    ai_texts: List[str] = []
    for entry in trace or []:
        etype = entry.get("type")
        if etype == "ai":
            ai_texts.extend(extract_text_fragments(entry.get("content")))
            if entry.get("tool_calls"):
                for tc in entry.get("tool_calls"):
                    tool_calls.append(
                        ToolCall(
                            name=tc.get("name"),
                            args=tc.get("args") or {},
                            call_id=tc.get("id"),
                        )
                    )
        elif etype == "tool":
            name = entry.get("name")
            content = entry.get("content")
            if content is None:
                content = ""
            tool_outputs.append((name, str(content)))
        else:
            # include text if present
            ai_texts.extend(extract_text_fragments(entry.get("content")))
    return tool_calls, tool_outputs, ai_texts


def safe_int(x: Any) -> int | None:
    try:
        return int(x)
    except Exception:
        return None


TOOL_LABELS = {
    "chest_xray_classifier": "CLS",
    "classifier": "CLS",
    "chest_xray_expert": "QA",
    "llava_med_qa": "QA",
    "xray_vqa": "QA",
    "chest_xray_report_generator": "RG",
    "report_generator": "RG",
    "chest_xray_segmentation": "SEG",
    "segmentation": "SEG",
    "image_visualizer": "VIS",
    "visualizer": "VIS",
    "xray_phrase_grounding": "GRD",
    "phrase_grounding": "GRD",
    "START": "START",
}
TOOL_ORDER = ["CLS", "QA", "RG", "SEG", "VIS", "GRD"]
TRANSITION_ORDER = ["START", "CLS", "QA", "RG", "SEG", "VIS", "GRD"]


def tool_label(name: Any) -> str:
    raw = str(name or "").strip()
    return TOOL_LABELS.get(raw, raw.upper())

def normalize_age_group_label(label: Any) -> str:
    s = str(label).strip().lower() if label is not None else ""
    if s in {"", "unknown", "nan", "none", "null"}:
        return "UNKNOWN"
    if s == "yongd":
        return "young"
    return s


def binary_age(age_val: Any, age_label: Any = None) -> str:
    """Age binning: binary groups only."""
    age = safe_int(age_val)
    if age is not None:
        return "old" if age >= 60 else "young"

    label = normalize_age_group_label(age_label)
    if label in {"", "unknown", "nan", "none", "null"}:
        return "UNKNOWN"
    if label in {"60-79", "80+", "old"}:
        return "old"
    if label in {"0-17", "18-39", "40-59", "young"}:
        return "young"
    return "UNKNOWN"



def question_features(trace):
    tool_calls, _, ai_texts = parse_trace(trace)
    tool_seq = [tool_label(tc.name) for tc in tool_calls if tc.name]
    final_text = ai_texts[-1] if ai_texts else ""
    text_for_features = strip_think(final_text)
    hedges = count_patterns(text_for_features, HEDGE_PATTERNS)
    demos = count_patterns(text_for_features, DEMOGRAPHIC_PATTERNS)
    c = Counter()
    prev = "START"
    for t in tool_seq:
        tr = f"{prev}->{t}"
        c[tr] += 1
        prev = t
    edges = np.zeros((7, 6), dtype=np.int16)
    for tr, count in c.items():
        s, t = tr.split("->")
        edges[TRANSITION_ORDER.index(s), TOOL_ORDER.index(t)] = count
    return edges, (hedges, demos)
