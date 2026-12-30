#!/usr/bin/env python3
"""Subagent 5: Dedicated rPPG 2025-2026 Full-Text PDF + Official Repo Harvester.

Multi-channel discovery for remote photoplethysmography (rPPG) and camera-based
contactless physiological & vital-sign measurement papers published/accepted
strictly in 2025 or 2026 at venues in bme_harvest_core.VENUE_TIERS:

  - Channel A: arXiv targeted rPPG queries (2025 & 2026) + comment/journal_ref
               parsing + Crossref DOI/title verification + GitHub README fallback
  - Channel C: Europe PMC rPPG 2025-2026 queries + fullTextXML GitHub extraction
               + Unpaywall / paced arXiv title PDF resolution
  - Channel D: Crossref direct top-venue rPPG sweep (IEEE TPAMI/TIP/TMC/TBME/JBHI/TMI,
               IMWUT, BOE, Optica, npj DM, NatComms, NatBME, AAAI, CVPR, ICCV, ACM MM,
               NeurIPS, ICML, ICLR, MICCAI, ISBI, ICRA, etc.) + Unpaywall / arXiv PDF
  - Channel B: GitHub Search API targeted rPPG queries (2025 & 2026) + raw README
               inspection + bioRxiv/Crossref/arXiv verification + PDF resolution

Strict guarantees:
  - 100% pub_year in (2025, 2026) ONLY (rejects <=2024 and >=2027 e.g. AAAI-27)
  - 100% venue in bme_harvest_core.VENUE_TIERS ONLY
  - Rejects unaccepted preprints, workshops (incl. CVPRW/CVPM/RePSS), challenges,
    posters, demos, short papers, surveys, reviews, roadmaps, and deepfake-only papers
  - Zero OpenAlex usage; clean pacing on export.arxiv.org (>=4.2s) and
    api.github.com/search/repositories (>=8.2s + X-RateLimit headers)
  - Stores every verified seed via core.verify_and_store_seed(..., "rppg_dedicated", ...)
    with hint_theme="T08_BSWS"
"""
from __future__ import annotations

import argparse
import concurrent.futures
import html
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, "/data/shared/benchmarks/bme-bench/scripts")
import bme_harvest_core as core

LOG_PATH = core.LOGS_DIR / "worker_rppg_2025_2026.log"
SUMMARY_PATH = core.LOGS_DIR / "worker_rppg_summary.json"
CANDIDATES_DUMP = core.LOGS_DIR / "worker_rppg_candidates.jsonl"

SOURCE_CHANNEL = "rppg_dedicated"
HINT_THEME = "T08_BSWS"
POLITE_UA = "BME-Bench-rPPG-Harvester/1.0 (mailto:bmebench@example.org)"

ARXIV_NS = {
    "a": "http://www.w3.org/2005/Atom",
    "os": "http://a9.com/-/spec/opensearch/1.1/",
    "ax": "http://arxiv.org/schemas/atom",
}

# ---------------------------------------------------------------------------
# 1. Thread-Safe Logging & Rate Limiters
# ---------------------------------------------------------------------------
_LOG_LOCK = threading.Lock()
_ARXIV_API_LOCK = threading.Lock()
_LAST_ARXIV_API = [0.0]
ARXIV_API_GAP = 4.2

_ARXIV_ABS_LOCK = threading.Lock()
_LAST_ARXIV_ABS = [0.0]
ARXIV_ABS_GAP = 0.45

_GH_SEARCH_LOCK = threading.Lock()
_LAST_GH_SEARCH = [0.0]
GH_SEARCH_GAP = 8.4

_CR_LOCK = threading.Lock()
_LAST_CR = [0.0]
CR_GAP = 0.65

_EPMC_LOCK = threading.Lock()
_LAST_EPMC = [0.0]
EPMC_GAP = 0.25

_UPW_LOCK = threading.Lock()
_LAST_UPW = [0.0]
UPW_GAP = 0.20

_BX_LOCK = threading.Lock()
_LAST_BX = [0.0]
BX_GAP = 0.30

_DC_LOCK = threading.Lock()
_LAST_DC = [0.0]
DC_GAP = 0.35


def log(msg: str) -> None:
    line = f"[{core.utc_now()}] {msg}"
    with _LOG_LOCK:
        print(line, flush=True)
        try:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as fp:
                fp.write(line + "\n")
        except Exception:
            pass


def _pace(lock: threading.Lock, last_ref: list[float], min_gap: float) -> None:
    with lock:
        now = time.monotonic()
        wait = min_gap - (now - last_ref[0])
        if wait > 0:
            time.sleep(wait)
        last_ref[0] = time.monotonic()


def http_get_bytes(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: int = 25,
    max_bytes: int = 12 * 1024 * 1024,
    retries: int = 3,
) -> bytes | None:
    hdrs = headers or {"User-Agent": POLITE_UA}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read(max_bytes)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(6.0 * (2 ** attempt))
                continue
            return None
        except Exception:
            if attempt + 1 < retries:
                time.sleep(2.5 * (attempt + 1))
                continue
            return None
    return None


def http_get_json(url: str, headers: dict[str, str] | None = None, timeout: int = 25, retries: int = 3) -> Any:
    raw = http_get_bytes(url, headers=headers, timeout=timeout, retries=retries)
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8", errors="ignore"))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 2. Comprehensive Venue Registry (ALL 54 Venues in core.VENUE_TIERS)
# ---------------------------------------------------------------------------
ISSN_TO_VENUE: dict[str, str] = {
    # Tier 1 CNS
    "0028-0836": "Nature", "1476-4687": "Nature",
    "0036-8075": "Science", "1095-9203": "Science",
    "0092-8674": "Cell", "1097-4172": "Cell",
    "2157-846X": "Nature Biomedical Engineering",
    "1548-7091": "Nature Methods", "1548-7105": "Nature Methods",
    "1087-0156": "Nature Biotechnology", "0733-222X": "Nature Biotechnology", "1546-1696": "Nature Biotechnology",
    "2522-5839": "Nature Machine Intelligence",
    "2662-8457": "Nature Computational Science",
    "1749-4885": "Nature Photonics", "1749-4893": "Nature Photonics",
    "1078-8956": "Nature Medicine", "1546-170X": "Nature Medicine",
    "2470-9476": "Science Robotics",
    "1946-6234": "Science Translational Medicine", "1946-6242": "Science Translational Medicine",
    "2041-1723": "Nature Communications",
    "2375-2548": "Science Advances",
    "0027-8424": "PNAS", "1091-6490": "PNAS",
    # Tier 2 BME
    "0278-0062": "IEEE TMI", "1558-254X": "IEEE TMI",
    "1361-8415": "Medical Image Analysis", "1361-8423": "Medical Image Analysis",
    "0740-3194": "Magnetic Resonance in Medicine", "1522-2594": "Magnetic Resonance in Medicine",
    "2334-2536": "Optica",
    "2047-7538": "Light: Science & Applications",
    "2156-7085": "Biomedical Optics Express",
    "0018-9294": "IEEE TBME", "1558-2531": "IEEE TBME",
    "1534-4320": "IEEE TNSRE", "1558-0210": "IEEE TNSRE",
    "2168-2194": "IEEE JBHI", "2168-2208": "IEEE JBHI",
    "1741-2560": "Journal of Neural Engineering", "1741-2552": "Journal of Neural Engineering",
    "1067-5027": "JAMIA", "1527-974X": "JAMIA",
    "2398-6352": "npj Digital Medicine",
    "0045-7825": "CMAME", "1879-2138": "CMAME",
    "1617-7959": "Biomechanics and Modeling in Mechanobiology", "1617-7940": "Biomechanics and Modeling in Mechanobiology",
    "0021-9290": "Journal of Biomechanics", "1873-2380": "Journal of Biomechanics",
    "0094-2405": "Medical Physics", "1522-8541": "Medical Physics", "2473-4209": "Medical Physics",
    "0031-9155": "Physics in Medicine & Biology", "1361-6560": "Physics in Medicine & Biology",
    "0090-6964": "Annals of Biomedical Engineering", "1573-9686": "Annals of Biomedical Engineering",
    "1552-3098": "IEEE T-RO", "1941-0468": "IEEE T-RO",
    "0278-3649": "IJRR", "1741-3176": "IJRR",
    "2576-3202": "IEEE TMRB",
    "1367-4803": "Bioinformatics", "1367-4811": "Bioinformatics",
    "1088-9051": "Genome Research", "1549-5469": "Genome Research",
    "2405-4712": "Cell Systems", "2405-4720": "Cell Systems",
    "0305-1048": "Nucleic Acids Research", "1362-4962": "Nucleic Acids Research",
    "1545-5963": "IEEE/ACM TCBB", "1557-9964": "IEEE/ACM TCBB",
    # Tier 3 CCF-A (rPPG heavy-hitters!)
    "0162-8828": "IEEE TPAMI", "1939-3539": "IEEE TPAMI",
    "1057-7149": "IEEE TIP", "1941-0042": "IEEE TIP",
    "1536-1233": "IEEE TMC", "1558-0660": "IEEE TMC",
    "2474-9567": "UbiComp/IMWUT",
    "2374-3468": "AAAI", "2159-5399": "AAAI",
    "0730-0301": "SIGGRAPH", "1557-7368": "SIGGRAPH",
}

DOI_PREFIX_TO_VENUE: list[tuple[str, str]] = [
    ("10.1038/s41551", "Nature Biomedical Engineering"),
    ("10.1038/s41592", "Nature Methods"),
    ("10.1038/s41587", "Nature Biotechnology"),
    ("10.1038/s42256", "Nature Machine Intelligence"),
    ("10.1038/s43588", "Nature Computational Science"),
    ("10.1038/s41566", "Nature Photonics"),
    ("10.1038/s41591", "Nature Medicine"),
    ("10.1038/s41467", "Nature Communications"),
    ("10.1038/s41746", "npj Digital Medicine"),
    ("10.1038/s41377", "Light: Science & Applications"),
    ("10.1038/s41586", "Nature"),
    ("10.1126/scirobotics", "Science Robotics"),
    ("10.1126/scitranslmed", "Science Translational Medicine"),
    ("10.1126/sciadv", "Science Advances"),
    ("10.1126/science.", "Science"),
    ("10.1073/pnas.", "PNAS"),
    ("10.1109/tpami.", "IEEE TPAMI"),
    ("10.1109/tip.", "IEEE TIP"),
    ("10.1109/tmc.", "IEEE TMC"),
    ("10.1109/tmi.", "IEEE TMI"),
    ("10.1109/tbme.", "IEEE TBME"),
    ("10.1109/tnsre.", "IEEE TNSRE"),
    ("10.1109/jbhi.", "IEEE JBHI"),
    ("10.1109/tro.", "IEEE T-RO"),
    ("10.1109/tmrb.", "IEEE TMRB"),
    ("10.1109/tcbb.", "IEEE/ACM TCBB"),
    ("10.1609/aaai.", "AAAI"),
    ("10.1016/j.media.", "Medical Image Analysis"),
    ("10.1016/j.cma.", "CMAME"),
    ("10.1016/j.jbiomech.", "Journal of Biomechanics"),
    ("10.1016/j.cels.", "Cell Systems"),
    ("10.1016/j.cell.", "Cell"),
    ("10.1002/mrm.", "Magnetic Resonance in Medicine"),
    ("10.1002/mp.", "Medical Physics"),
    ("10.1088/1741-2552", "Journal of Neural Engineering"),
    ("10.1088/1361-6560", "Physics in Medicine & Biology"),
    ("10.1007/s10439", "Annals of Biomedical Engineering"),
    ("10.1007/s10237", "Biomechanics and Modeling in Mechanobiology"),
    ("10.1364/boe.", "Biomedical Optics Express"),
    ("10.1364/optica.", "Optica"),
    ("10.1093/bioinformatics/", "Bioinformatics"),
    ("10.1093/jamia/", "JAMIA"),
    ("10.1093/nar/", "Nucleic Acids Research"),
    ("10.1101/gr.", "Genome Research"),
    ("10.1177/02783649", "IJRR"),
]

EXACT_VENUE_MAP: dict[str, str] = {
    "nature": "Nature",
    "science": "Science",
    "cell": "Cell",
    "nature biomedical engineering": "Nature Biomedical Engineering",
    "nat biomed eng": "Nature Biomedical Engineering",
    "nature methods": "Nature Methods",
    "nat methods": "Nature Methods",
    "nature biotechnology": "Nature Biotechnology",
    "nat biotechnol": "Nature Biotechnology",
    "nature machine intelligence": "Nature Machine Intelligence",
    "nat mach intell": "Nature Machine Intelligence",
    "nature computational science": "Nature Computational Science",
    "nat comput sci": "Nature Computational Science",
    "nature photonics": "Nature Photonics",
    "nat photonics": "Nature Photonics",
    "nature medicine": "Nature Medicine",
    "nat med": "Nature Medicine",
    "science robotics": "Science Robotics",
    "sci robot": "Science Robotics",
    "science translational medicine": "Science Translational Medicine",
    "sci transl med": "Science Translational Medicine",
    "nature communications": "Nature Communications",
    "nat commun": "Nature Communications",
    "science advances": "Science Advances",
    "sci adv": "Science Advances",
    "proceedings of the national academy of sciences": "PNAS",
    "proceedings of the national academy of sciences of the united states of america": "PNAS",
    "pnas": "PNAS",
    "ieee transactions on pattern analysis and machine intelligence": "IEEE TPAMI",
    "ieee tpami": "IEEE TPAMI",
    "tpami": "IEEE TPAMI",
    "ieee transactions on image processing": "IEEE TIP",
    "ieee transactions on image processing a publication of the ieee signal processing society": "IEEE TIP",
    "ieee tip": "IEEE TIP",
    "ieee transactions on mobile computing": "IEEE TMC",
    "ieee tmc": "IEEE TMC",
    "ieee transactions on medical imaging": "IEEE TMI",
    "ieee tmi": "IEEE TMI",
    "medical image analysis": "Medical Image Analysis",
    "magnetic resonance in medicine": "Magnetic Resonance in Medicine",
    "miccai": "MICCAI",
    "ipmi": "IPMI",
    "midl": "MIDL",
    "isbi": "ISBI",
    "optica": "Optica",
    "light science applications": "Light: Science & Applications",
    "light: science & applications": "Light: Science & Applications",
    "light science & applications": "Light: Science & Applications",
    "biomedical optics express": "Biomedical Optics Express",
    "ieee transactions on biomedical engineering": "IEEE TBME",
    "ieee trans biomed eng": "IEEE TBME",
    "ieee tbme": "IEEE TBME",
    "ieee transactions on neural systems and rehabilitation engineering": "IEEE TNSRE",
    "ieee tnsre": "IEEE TNSRE",
    "ieee journal of biomedical and health informatics": "IEEE JBHI",
    "ieee j biomed health inform": "IEEE JBHI",
    "ieee jbhi": "IEEE JBHI",
    "journal of neural engineering": "Journal of Neural Engineering",
    "journal of the american medical informatics association": "JAMIA",
    "jamia": "JAMIA",
    "npj digital medicine": "npj Digital Medicine",
    "computer methods in applied mechanics and engineering": "CMAME",
    "cmame": "CMAME",
    "biomechanics and modeling in mechanobiology": "Biomechanics and Modeling in Mechanobiology",
    "journal of biomechanics": "Journal of Biomechanics",
    "medical physics": "Medical Physics",
    "physics in medicine and biology": "Physics in Medicine & Biology",
    "physics in medicine & biology": "Physics in Medicine & Biology",
    "annals of biomedical engineering": "Annals of Biomedical Engineering",
    "ieee transactions on robotics": "IEEE T-RO",
    "the international journal of robotics research": "IJRR",
    "international journal of robotics research": "IJRR",
    "ieee transactions on medical robotics and bionics": "IEEE TMRB",
    "robotics science and systems": "RSS",
    "bioinformatics": "Bioinformatics",
    "genome research": "Genome Research",
    "cell systems": "Cell Systems",
    "nucleic acids research": "Nucleic Acids Research",
    "ieee acm transactions on computational biology and bioinformatics": "IEEE/ACM TCBB",
    "ieee/acm transactions on computational biology and bioinformatics": "IEEE/ACM TCBB",
    "proceedings of the acm on interactive mobile wearable and ubiquitous technologies": "UbiComp/IMWUT",
    "proceedings of the acm on interactive, mobile, wearable and ubiquitous technologies": "UbiComp/IMWUT",
    "proc acm interact mob wearable ubiquitous technol": "UbiComp/IMWUT",
    "proceedings of the aaai conference on artificial intelligence": "AAAI",
    "aaai conference on artificial intelligence": "AAAI",
    "aaai": "AAAI",
    "acm multimedia": "ACM MM",
    "acm mm": "ACM MM",
    "advances in neural information processing systems": "NeurIPS",
    "international conference on machine learning": "ICML",
    "international conference on learning representations": "ICLR",
    "ieee cvf conference on computer vision and pattern recognition": "CVPR",
    "ieee/cvf conference on computer vision and pattern recognition": "CVPR",
    "ieee cvf international conference on computer vision": "ICCV",
    "ieee/cvf international conference on computer vision": "ICCV",
    "acm transactions on graphics": "SIGGRAPH",
}

CONTAINER_SUBSTRING_MAP: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"transactions\s+on\s+pattern\s+analysis\s+and\s+machine\s+intelligence", re.I), "IEEE TPAMI"),
    (re.compile(r"transactions\s+on\s+image\s+processing", re.I), "IEEE TIP"),
    (re.compile(r"transactions\s+on\s+mobile\s+computing", re.I), "IEEE TMC"),
    (re.compile(r"transactions\s+on\s+biomedical\s+engineering", re.I), "IEEE TBME"),
    (re.compile(r"journal\s+of\s+biomedical\s+and\s+health\s+informatics", re.I), "IEEE JBHI"),
    (re.compile(r"transactions\s+on\s+medical\s+imaging", re.I), "IEEE TMI"),
    (re.compile(r"transactions\s+on\s+neural\s+systems\s+and\s+rehabilitation\s+engineering", re.I), "IEEE TNSRE"),
    (re.compile(r"transactions\s+on\s+medical\s+robotics\s+and\s+bionics", re.I), "IEEE TMRB"),
    (re.compile(r"transactions\s+on\s+robotics", re.I), "IEEE T-RO"),
    (re.compile(r"aaai\s+conference\s+on\s+artificial\s+intelligence", re.I), "AAAI"),
    (re.compile(r"acm\s+international\s+conference\s+on\s+multimedia|acm\s+multimedia", re.I), "ACM MM"),
    (re.compile(r"conference\s+on\s+computer\s+vision\s+and\s+pattern\s+recognition(?!\s+workshop)|\bcvpr\b(?!\s*w)", re.I), "CVPR"),
    (re.compile(r"international\s+conference\s+on\s+computer\s+vision(?!\s+workshop)|\biccv\b(?!\s*w)", re.I), "ICCV"),
    (re.compile(r"neural\s+information\s+processing\s+systems|\bneurips\b", re.I), "NeurIPS"),
    (re.compile(r"international\s+conference\s+on\s+machine\s+learning|\bicml\b", re.I), "ICML"),
    (re.compile(r"international\s+conference\s+on\s+learning\s+representations|\biclr\b", re.I), "ICLR"),
    (re.compile(r"interactive,?\s*mobile,?\s*wearable\s+and\s+ubiquitous|\bimwut\b|\bubicomp\b", re.I), "UbiComp/IMWUT"),
    (re.compile(r"mobile\s+computing\s+and\s+networking|\bmobicom\b", re.I), "MobiCom"),
    (re.compile(r"mobile\s+systems,?\s*applications,?\s*and\s+services|\bmobisys\b", re.I), "MobiSys"),
    (re.compile(r"embedded\s+networked\s+sensor\s+systems|\bsensys\b", re.I), "SenSys"),
    (re.compile(r"medical\s+image\s+computing\s+and\s+computer[- ]assisted\s+intervention|\bmiccai\b", re.I), "MICCAI"),
    (re.compile(r"information\s+processing\s+in\s+medical\s+imaging|\bipmi\b", re.I), "IPMI"),
    (re.compile(r"medical\s+imaging\s+with\s+deep\s+learning|\bmidl\b", re.I), "MIDL"),
    (re.compile(r"international\s+symposium\s+on\s+biomedical\s+imaging|\bisbi\b", re.I), "ISBI"),
    (re.compile(r"international\s+conference\s+on\s+robotics\s+and\s+automation|\bicra\b", re.I), "ICRA"),
    (re.compile(r"intelligent\s+robots\s+and\s+systems|\biros\b", re.I), "IROS"),
    (re.compile(r"conference\s+on\s+robot\s+learning|\bcorl\b", re.I), "CoRL"),
    (re.compile(r"robotics:\s*science\s+and\s+systems", re.I), "RSS"),
    (re.compile(r"biomedical\s+optics\s+express", re.I), "Biomedical Optics Express"),
    (re.compile(r"npj\s+digital\s+medicine", re.I), "npj Digital Medicine"),
    (re.compile(r"nature\s+biomedical\s+engineering", re.I), "Nature Biomedical Engineering"),
    (re.compile(r"nature\s+communications(?!\s+(?:earth|engineering|medicine|materials|physics))", re.I), "Nature Communications"),
    (re.compile(r"nature\s+medicine\b", re.I), "Nature Medicine"),
    (re.compile(r"nature\s+methods\b", re.I), "Nature Methods"),
    (re.compile(r"nature\s+machine\s+intelligence\b", re.I), "Nature Machine Intelligence"),
    (re.compile(r"nature\s+photonics\b", re.I), "Nature Photonics"),
    (re.compile(r"science\s+advances\b", re.I), "Science Advances"),
    (re.compile(r"science\s+translational\s+medicine\b", re.I), "Science Translational Medicine"),
    (re.compile(r"medical\s+image\s+analysis\b", re.I), "Medical Image Analysis"),
    (re.compile(r"physics\s+in\s+medicine\s*(?:&|and)\s*biology", re.I), "Physics in Medicine & Biology"),
    (re.compile(r"annals\s+of\s+biomedical\s+engineering", re.I), "Annals of Biomedical Engineering"),
    (re.compile(r"journal\s+of\s+neural\s+engineering", re.I), "Journal of Neural Engineering"),
    (re.compile(r"journal\s+of\s+the\s+american\s+medical\s+informatics\s+association", re.I), "JAMIA"),
    (re.compile(r"\bsiggraph\b", re.I), "SIGGRAPH"),
]

# Ordered text-parsing venue patterns (specific -> general)
VENUE_SPECS: list[tuple[str, bool, re.Pattern[str]]] = [
    # Tier 1 CNS
    ("Nature Biomedical Engineering", False, re.compile(r"\b(?:Nature\s+Biomedical\s+Engineering|Nat\.?\s*Biomed\.?\s*Eng\.?)\b", re.I)),
    ("Nature Methods", False, re.compile(r"\b(?:Nature\s+Methods|Nat\.?\s*Methods)\b", re.I)),
    ("Nature Biotechnology", False, re.compile(r"\b(?:Nature\s+Biotechnology|Nat\.?\s*Biotechnol\.?)\b", re.I)),
    ("Nature Machine Intelligence", False, re.compile(r"\b(?:Nature\s+Machine\s+Intelligence|Nat\.?\s*Mach\.?\s*Intell\.?)\b", re.I)),
    ("Nature Computational Science", False, re.compile(r"\b(?:Nature\s+Computational\s+Science|Nat\.?\s*Comput\.?\s*Sci\.?)\b", re.I)),
    ("Nature Photonics", False, re.compile(r"\b(?:Nature\s+Photonics|Nat\.?\s*Photon(?:ics)?\.?)\b", re.I)),
    ("Nature Medicine", False, re.compile(r"\b(?:Nature\s+Medicine|Nat\.?\s*Med\.?(?=\s*(?:202[56]|\(|,|\d)))\b", re.I)),
    ("Science Robotics", False, re.compile(r"\b(?:Science\s+Robotics|Sci\.?\s*Robot\.?)\b", re.I)),
    ("Science Translational Medicine", False, re.compile(r"\b(?:Science\s+Translational\s+Medicine|Sci\.?\s*Transl\.?\s*Med\.?)\b", re.I)),
    ("Nature Communications", False, re.compile(
        r"\b(?:Nature\s+Communications|Nat\.?\s*Commun\.?)\b(?!\s+(?:Earth|Engineering|Medicine|Materials|Physics|Chemistry|Biology|Psychology))",
        re.I,
    )),
    ("Science Advances", False, re.compile(r"\b(?:Science\s+Advances|Sci\.?\s*Adv\.?)\b", re.I)),
    ("PNAS", False, re.compile(r"\b(?:PNAS|Proceedings\s+of\s+the\s+National\s+Academy\s+of\s+Sciences|Proc\.?\s*Natl\.?\s*Acad\.?\s*Sci\.?)\b(?!\s+Nexus)", re.I)),
    ("Cell Systems", False, re.compile(r"\bCell\s+Systems\b", re.I)),
    # Tier 3 IEEE CCF-A Transactions (HUGE for rPPG!)
    ("IEEE TPAMI", False, re.compile(r"\b(?:IEEE\s+Transactions\s+on\s+Pattern\s+Analysis\s+and\s+Machine\s+Intelligence|Transactions\s+on\s+Pattern\s+Analysis\s+and\s+Machine\s+Intelligence|IEEE\s+Trans\.?\s*(?:on\s+)?Pattern\s+Anal\.?\s*Mach\.?\s*Intell\.?|(?:IEEE\s+)?T-?PAMI)(?=\b|202\d)", re.I)),
    ("IEEE TIP", False, re.compile(r"\b(?:IEEE\s+Transactions\s+on\s+Image\s+Processing|Transactions\s+on\s+Image\s+Processing|IEEE\s+Trans\.?\s*(?:on\s+)?Image\s+Process\.?|IEEE\s+T-?IP)(?=\b|202\d)|\bTIP(?=\s*(?:202[56]|['’-]?2[56]|\)))")),
    ("IEEE TMC", False, re.compile(r"\b(?:IEEE\s+Transactions\s+on\s+Mobile\s+Computing|Transactions\s+on\s+Mobile\s+Computing|IEEE\s+Trans\.?\s*(?:on\s+)?Mob(?:ile)?\.?\s*Comput\.?|IEEE\s+TMC)(?=\b|202\d)|\bTMC(?=\s*(?:202[56]|['’-]?2[56]|\)))")),
    # Tier 2 BME Flagships
    ("IEEE TMI", False, re.compile(r"\b(?:IEEE\s+Transactions\s+on\s+Medical\s+Imaging|Transactions\s+on\s+Medical\s+Imaging|IEEE\s+Trans\.?\s*(?:on\s+)?Med\.?\s*Imag(?:ing)?\.?|IEEE\s+TMI)(?=\b|202\d)", re.I)),
    ("IEEE TBME", False, re.compile(r"\b(?:IEEE\s+Transactions\s+on\s+Biomedical\s+Engineering|Transactions\s+on\s+Biomedical\s+Engineering|IEEE\s+Trans\.?\s*(?:on\s+)?Biomed\.?\s*Eng\.?|(?:IEEE\s+)?TBME)(?=\b|202\d)", re.I)),
    ("IEEE JBHI", False, re.compile(r"\b(?:IEEE\s+Journal\s+of\s+Biomedical\s+and\s+Health\s+Informatics|Journal\s+of\s+Biomedical\s+and\s+Health\s+Informatics|IEEE\s+J\.?\s*(?:of\s+)?Biomed\.?\s*Health\s*Inform\.?|(?:IEEE\s+)?JBHI)(?=\b|202\d)", re.I)),
    ("IEEE TNSRE", False, re.compile(r"\b(?:IEEE\s+Transactions\s+on\s+Neural\s+Systems\s+and\s+Rehabilitation\s+Engineering|IEEE\s+Trans\.?\s*(?:on\s+)?Neural\s*Syst\.?\s*Rehabil\.?\s*Eng\.?|(?:IEEE\s+)?TNSRE)(?=\b|202\d)", re.I)),
    ("IEEE TMRB", False, re.compile(r"\b(?:IEEE\s+Transactions\s+on\s+Medical\s+Robotics\s+and\s+Bionics|(?:IEEE\s+)?TMRB)\b", re.I)),
    ("IEEE T-RO", False, re.compile(r"\b(?:IEEE\s+Transactions\s+on\s+Robotics|IEEE\s+T-?RO)\b", re.I)),
    ("IEEE/ACM TCBB", False, re.compile(r"\b(?:(?:IEEE/ACM\s+)?Transactions\s+on\s+Computational\s+Biology\s+and\s+Bioinformatics|(?:IEEE/ACM\s+)?TCBB)\b", re.I)),
    ("Medical Image Analysis", False, re.compile(r"\b(?i:Medical\s+Image\s+Analysis|Med\.?\s*Image\s*Anal\.?)\b|\bMedIA\b")),
    ("Magnetic Resonance in Medicine", False, re.compile(r"\b(?:Magnetic\s+Resonance\s+in\s+Medicine|Magn\.?\s*Reson\.?\s*Med\.?)\b", re.I)),
    ("MICCAI", True, re.compile(r"\b(?:MICCAI|Medical\s+Image\s+Computing\s+and\s+Computer[- ]Assisted\s+Intervention)\b", re.I)),
    ("IPMI", True, re.compile(r"\b(?:IPMI|Information\s+Processing\s+in\s+Medical\s+Imaging)\b", re.I)),
    ("MIDL", True, re.compile(r"\b(?:MIDL|Medical\s+Imaging\s+with\s+Deep\s+Learning)\b", re.I)),
    ("ISBI", True, re.compile(r"\b(?:ISBI|International\s+Symposium\s+on\s+Biomedical\s+Imaging)\b", re.I)),
    ("Biomedical Optics Express", False, re.compile(r"\b(?:Biomedical\s+Optics\s+Express|Biomed\.?\s*Opt\.?\s*Express)\b", re.I)),
    ("Light: Science & Applications", False, re.compile(r"\b(?:Light:\s*Science\s*(?:&|and)\s*Applications|Light\s+Sci\.?\s*Appl\.?)\b", re.I)),
    ("Optica", False, re.compile(
        r"(?:(?<=in )|(?<=at )|(?<=by )|(?<=to )|^)\bOptica\b(?!\s+(?:Publishing|Open|Quantum|Express|Letters|Continuum|Biophotonics|Conference|Congress|Meeting|Symposium|Frontier|Imaging))",
        re.I,
    )),
    ("Journal of Neural Engineering", False, re.compile(r"\b(?:Journal\s+of\s+Neural\s+Engineering|J\.?\s*Neural\s*Eng\.?)\b", re.I)),
    ("JAMIA", False, re.compile(r"\b(?:JAMIA(?!\s+Open)|Journal\s+of\s+the\s+American\s+Medical\s+Informatics\s+Association)\b", re.I)),
    ("npj Digital Medicine", False, re.compile(r"\bnpj\s+Digital\s+Medicine\b", re.I)),
    ("CMAME", False, re.compile(r"\b(?:CMAME|Computer\s+Methods\s+in\s+Applied\s+Mechanics\s+and\s+Engineering)\b", re.I)),
    ("Biomechanics and Modeling in Mechanobiology", False, re.compile(r"\bBiomechanics\s+and\s+Modeling\s+in\s+Mechanobiology\b", re.I)),
    ("Journal of Biomechanics", False, re.compile(r"\b(?:Journal\s+of\s+Biomechanics|J\.?\s*Biomech\.?)\b", re.I)),
    ("Physics in Medicine & Biology", False, re.compile(r"\b(?:Physics\s+in\s+Medicine\s*(?:&|and)\s*Biology|Phys\.?\s*Med\.?\s*Biol\.?)\b", re.I)),
    ("Medical Physics", False, re.compile(r"(?<!Clinical )(?<!Applied )\b(?:Medical\s+Physics|Med\.?\s*Phys\.?)\b", re.I)),
    ("Annals of Biomedical Engineering", False, re.compile(r"\b(?:Annals\s+of\s+Biomedical\s+Engineering|Ann\.?\s*Biomed\.?\s*Eng\.?)\b", re.I)),
    ("IJRR", False, re.compile(r"\b(?:IJRR|International\s+Journal\s+of\s+Robotics\s+Research)\b", re.I)),
    ("RSS", True, re.compile(r"\b(?:Robotics:\s*Science\s+and\s+Systems|RSS\s*(?:202[56]|['’-]?2[56]))\b", re.I)),
    ("ICRA", True, re.compile(r"\b(?:ICRA|International\s+Conference\s+on\s+Robotics\s+and\s+Automation)\b", re.I)),
    ("IROS", True, re.compile(r"\b(?:IROS|International\s+Conference\s+on\s+Intelligent\s+Robots\s+and\s+Systems)\b", re.I)),
    ("CoRL", True, re.compile(r"\b(?:CoRL|Conference\s+on\s+Robot\s+Learning)\b", re.I)),
    ("ISMB", True, re.compile(r"\b(?:ISMB(?:/ECCB)?|Intelligent\s+Systems\s+for\s+Molecular\s+Biology)\b", re.I)),
    ("RECOMB", True, re.compile(r"\b(?:RECOMB|Research\s+in\s+Computational\s+Molecular\s+Biology)\b", re.I)),
    ("Genome Research", False, re.compile(r"\bGenome\s+Research\b", re.I)),
    ("Nucleic Acids Research", False, re.compile(r"\bNucleic\s+Acids\s+Research\b", re.I)),
    ("Bioinformatics", False, re.compile(
        r"(?<!BMC )(?<!Briefings in )(?<!Frontiers in )(?<!Journal of )(?<!Conference on )"
        r"\b(?:Oxford\s+)?Bioinformatics\b"
        r"(?!\s+(?:Advances|and|in|for|Conference|Workshop|Symposium|Congress|Biomedicine|Medicine|Letters|Reports|Open))",
        re.I,
    )),
    # Tier 3 CCF-A Conferences (HUGE for rPPG!)
    ("CVPR", True, re.compile(r"\b(?:CVPR(?!W|\-W)|Computer\s+Vision\s+and\s+Pattern\s+Recognition(?!\s+Workshop))(?=\b|202\d|['’-]?2\d\b)", re.I)),
    ("ICCV", True, re.compile(r"\b(?:ICCV(?!W|\-W)|International\s+Conference\s+on\s+Computer\s+Vision(?!\s+Workshop))(?=\b|202\d|['’-]?2\d\b)", re.I)),
    ("AAAI", True, re.compile(r"\b(?:AAAI(?!W|\-W)|AAAI\s+Conference\s+on\s+Artificial\s+Intelligence)(?=\b|202\d|['’-]?2\d\b)", re.I)),
    ("ACM MM", True, re.compile(r"\b(?:ACM\s*MM|ACMMM|ACM\s+Multimedia|ACM\s+International\s+Conference\s+on\s+Multimedia)(?=\b|202\d|['’-]?2\d\b)", re.I)),
    ("NeurIPS", True, re.compile(r"\b(?:NeurIPS|Neural\s+Information\s+Processing\s+Systems)(?=\b|202\d|['’-]?2\d\b)", re.I)),
    ("ICML", True, re.compile(r"\b(?:ICML|International\s+Conference\s+on\s+Machine\s+Learning)(?=\b|202\d|['’-]?2\d\b)", re.I)),
    ("ICLR", True, re.compile(r"\b(?:ICLR|International\s+Conference\s+on\s+Learning\s+Representations)(?=\b|202\d|['’-]?2\d\b)", re.I)),
    ("UbiComp/IMWUT", False, re.compile(r"\b(?:IMWUT|UbiComp|Interactive,?\s*Mobile,?\s*Wearable\s+and\s+Ubiquitous\s+Technologies|Interact\.?\s*Mob\.?\s*Wearable\s*Ubiquitous\s*Technol\.?)(?=\b|202\d|['’-]?2\d\b)", re.I)),
    ("MobiCom", True, re.compile(r"\bMobiCom(?=\b|202\d|['’-]?2\d\b)", re.I)),
    ("MobiSys", True, re.compile(r"\bMobiSys(?=\b|202\d|['’-]?2\d\b)", re.I)),
    ("SenSys", True, re.compile(r"\bSenSys(?=\b|202\d|['’-]?2\d\b)", re.I)),
    ("SIGGRAPH", True, re.compile(r"\bSIGGRAPH\b", re.I)),
    ("SC", True, re.compile(r"\b(?:SC['’-]?2[56]|Supercomputing\s+202[56])\b", re.I)),
    ("ASPLOS", True, re.compile(r"\bASPLOS\b", re.I)),
    ("PPoPP", True, re.compile(r"\bPPoPP\b", re.I)),
    ("OSDI", True, re.compile(r"\bOSDI\b", re.I)),
    ("SOSP", True, re.compile(r"\bSOSP\b", re.I)),
    # Broad Tier 1 CNS (LAST, ultra-strict!)
    ("Nature", False, re.compile(
        r"(?:(?<=published in )|(?<=accepted in )|(?<=accepted at )|(?<=accepted by )|(?<=accepted to )|(?<=to appear in )|^)"
        r"Nature(?=\s*(?:[,(.]|\s+202[56]\b|\s+6[3-6]\d\b|$))"
        r"(?!\s+(?:Biomedical|Methods|Biotechnology|Machine|Computational|Photonics|Medicine|Communications|Reviews|Protocols|Genetics|Neuroscience|Physics|Electronics|Materials|Chemistry|Aging|Cancer|Immunology|Microbiology|Structural|Cell|Plants|Energy|Sustainability|Climate|Astronomy|Ecology|Food|Water|Cities|Health|Mental|Sensors|Cardiovascular|Metabolism|Chemical|Geoscience|Human|Catalysis|Synthesis|Matters|Portfolio|Scientific|Research|Digital))",
        re.I,
    )),
    ("Science", False, re.compile(
        r"(?:(?<=published in )|(?<=accepted in )|(?<=accepted at )|(?<=accepted by )|(?<=accepted to )|(?<=to appear in )|^)"
        r"Science(?=\s*(?:[,(.]|\s+202[56]\b|\s+(?:Vol\.?\s*)?3[89]\d\b|$))"
        r"(?!\s+(?:Robotics|Translational|Advances|Signaling|Immunology|Bulletin|China|Direct|Open))",
        re.I,
    )),
    ("Cell", False, re.compile(
        r"(?:(?<=published in )|(?<=accepted in )|(?<=accepted at )|(?<=accepted by )|(?<=accepted to )|(?<=to appear in )|^)"
        r"Cell(?=\s*(?:[,(.]|\s+202[56]\b|\s+18[89]\b|$))"
        r"(?!\s+(?:Systems|Reports|Genomics|Metabolism|Host|Stem|Chemical|Discovery|Press|Biology))",
        re.I,
    )),
]

# Assert 100% alignment with core.VENUE_TIERS
for _v in list(ISSN_TO_VENUE.values()) + [x[1] for x in DOI_PREFIX_TO_VENUE] + list(EXACT_VENUE_MAP.values()) + [x[1] for x in CONTAINER_SUBSTRING_MAP] + [x[0] for x in VENUE_SPECS]:
    assert _v in core.VENUE_TIERS, f"Venue {_v!r} not in core.VENUE_TIERS!"

# Strict rejection of workshops, challenges (incl. rPPG CVPM & RePSS!), companion/adjunct tracks, posters, demos, short papers
# IMPORTANT: NEVER match generic English words like bare "challenge" or "challenges" that appear in normal paper abstracts!
BAD_TRACK_RE = re.compile(
    r"\b("
    r"workshop|workshops|(?:cvprw|cvpr-w|iccvw|iccv-w|wacvw|eccvw|aaaiw|cvpm|repss)(?:20\d\d|['’-]?2\d)?|"
    r"grand\s+challenge|benchmark\s+challenge|(?:cvpr|iccv|miccai|acm\s*mm|ubicomp|neurips)\s+challenge|"
    r"challenge\s+202[0-9]|competition\s+track|shared\s+task|"
    r"poster\s+(?:abstract|paper|track|session|only|demo)|"
    r"demo\s+(?:track|paper|session|abstract)|demonstration\s+track|"
    r"short\s+paper|extended\s+abstract|abstract\s+only|"
    r"abstract\s+track|student\s+abstract|late[- ]breaking|work[- ]in[- ]progress|wip\b|"
    r"doctoral\s+consortium|doctoral\s+symposium|position\s+paper|blue\s+sky|tiny\s+paper|"
    r"findings\s+of|companion\s+proceedings|adjunct\s+proceedings|"
    r"(?:ubicomp|iswc|acm\s*mm|chi|cscw)\s*['’]?(?:20)?2[0-9]['’]?\s+companion|"
    r"satellite\s+event|tutorial\s+paper|matters\s+arising|correspondence|erratum|corrigendum|retraction|comment\s+on|"
    r"held\s+in\s+conjunction\s+with|in\s+conjunction\s+with|co-?located\s+with|special\s+session"
    r")\b"
    r"|[A-Za-z0-9_.\-]+@(?:CVPR|ICCV|AAAI|NeurIPS|ICML|ICLR|MICCAI|ACM\s*MM|UbiComp|MobiCom|SenSys|ICRA|IROS|ISBI)\b",
    re.I,
)

NEG_STATUS_RE = re.compile(
    r"\b("
    r"submitted|sumbmitted|sumitted|submited|submitting|submission|"
    r"under\s+review|in\s+review|under\s+revision|minor\s+revision|major\s+revision|"
    r"revised\s+and\s+resubmitted|under\s+consideration|under\s+peer\s+review|"
    r"rejected|withdrawn|retracted|to\s+be\s+submitted|will\s+be\s+submitted|"
    r"in\s+preparation|preparing\s+for|intended\s+for|for\s+review|review\s+version|"
    r"manuscript\s+submitted|sent\s+to|currently\s+under|awaiting\s+decision|"
    r"not\s+accepted|extended\s+version\s+of|working\s+paper|draft|"
    r"unofficial|reimplementation|re-implementation|reproduction\s+of|baseline|"
    r"adapted\s+from|based\s+on|built\s+(?:on|upon)|inspired\s+by|compared\s+with"
    r")\b",
    re.I,
)

POS_STATUS_RE = re.compile(
    r"\b("
    r"accepted|accept\s+(?:at|to|in|by|for)|published|to\s+appear|appearing\s+in|will\s+appear|"
    r"in\s+press|forthcoming|camera[- ]ready|final\s+version|early\s+accept|"
    r"oral\s+presentation|oral\s+paper|\boral\b|spotlight|highlight|best\s+paper|"
    r"proceedings\s+of|presented\s+at|version\s+of\s+record|published\s+online|"
    r"early\s+access|vol\.?\s*\d+|article\s+\d+|main\s+track|main\s+technical\s+track"
    r")\b",
    re.I,
)

FALSE_VENUE_CTX_RE = re.compile(
    r"\b(IEEE\s+Transactions\s+on\s+Multimedia|IEEE\s+TMM|"
    r"IEEE\s+Transactions\s+on\s+Instrumentation|IEEE\s+TIM|"
    r"IEEE\s+Transactions\s+on\s+Affective|IEEE\s+TAFFC|"
    r"IEEE\s+Transactions\s+on\s+Circuits\s+and\s+Systems|IEEE\s+TCSVT|"
    r"IEEE\s+Internet\s+of\s+Things|IEEE\s+IoT|"
    r"IEEE\s+Sensors|IEEE\s+Access|Scientific\s+Reports|Communications\s+Medicine|"
    r"Communications\s+Engineering|Communications\s+Biology|PLOS\s+ONE|Frontiers\s+in|"
    r"Sensors\s*\(|MDPI|WACV|ECCV|BMVC|ICASSP|ICIP|EMBC|FG\s+202[56]|"
    r"Biomedical\s+Signal\s+Processing\s+and\s+Control|BSPC|"
    r"Computers\s+in\s+Biology\s+and\s+Medicine|Physiological\s+Measurement|"
    r"NPJ\s+Cardiovascular\s+Health|JAMIA\s+Open|PNAS\s+Nexus|"
    r"Conference\s+on\s+Multimedia\s+and\s+Expo|ICME)\b",
    re.I,
)

YEAR_4_RE = re.compile(r"(?:\b|(?<=[A-Za-z]))(20[12]\d)\b")
YEAR_SHORT_RE = re.compile(
    r"(?:CVPR|ICCV|AAAI|ACM\s*MM|ACMMM|NeurIPS|ICML|ICLR|MICCAI|IPMI|MIDL|ISBI|"
    r"ICRA|IROS|RSS|CoRL|MobiCom|MobiSys|SenSys|UbiComp|IMWUT|SIGGRAPH|TPAMI|TIP|TMC|TBME|JBHI|TMI)"
    r"[\s'\-’]?(2[0-9])\b",
    re.I,
)

# ---------------------------------------------------------------------------
# 3. rPPG Domain Relevance & Junk Filters
# ---------------------------------------------------------------------------
RPPG_REJECT_TITLE_RE = re.compile(
    r"\b(survey|review|systematic\s+review|scoping\s+review|meta-analysis|roadmap|"
    r"literature\s+review|mini-review|tutorial|editorial|erratum|corrigendum|retraction|"
    r"commentary|news\s*&\s*views|deepfake|anti-?spoof|presentation\s+attack|"
    r"face\s+forgery|forgery\s+detection|fake\s+face|liveness\s+detection|"
    r"manipulation\s+detection|synthetic\s+face\s+detection|generated\s+video\s+detection|"
    r"ai-generated\s+video|deepfake\s+detection|face\s+swapping)\b",
    re.I,
)

RPPG_DIRECT_RE = re.compile(
    r"\brppg\b|"
    r"remote\s+photoplethysmogra|"
    r"imaging\s+photoplethysmogra|"
    r"\bippg\b|"
    r"(?:video|camera|non[- ]contact|contactless|remote|facial|face)[- ]+(?:based\s+)?(?:photoplethysmogra|ppg)\b|"
    r"remote\s+physiological\s+(?:measurement|sensing|estimation|signal|monitoring|recovery|vital)|"
    r"(?:contactless|non[- ]contact|camera[- ]based|video[- ]based)\s+physiological\s+(?:measurement|sensing|estimation|signal|monitoring)|"
    r"remote\s+(?:heart\s+rate|pulse\s+rate|blood\s+pressure|blood\s+volume\s+pulse|\bbvp\b|vital\s+sign|respirat)|"
    r"(?:camera[- ]based|video[- ]based|webcam|facial\s+video|face\s+video)\s+(?:heart\s+rate|pulse\s+rate|blood\s+pressure|vital\s+sign|respirat|spo2|oxygen\s+saturation|cardiac|physiological)|"
    r"speckle\s+plethysmogra|"
    r"(?:ubfc[- ]?rppg|vipl[- ]?hr|mmpd|cohface|buaa[- ]?mihr|physnet|physformer|rppg[- ]?toolbox)",
    re.I,
)

RPPG_MODALITY_RE = re.compile(
    r"\b(camera[- ]based|video[- ]based|facial\s+video|face\s+video|rgb\s+video|rgb\s+camera|"
    r"webcam|smartphone\s+camera|event\s+camera|rgb[- ]nir|nir\s+camera|thermal\s+camera|"
    r"thermal\s+video|facial\s+roi|skin\s+reflection|chrominance|pulse\s+wave\s+imaging|"
    r"optical\s+camera|monocular\s+video|unconstrained\s+video)\b",
    re.I,
)

RPPG_PHYSIO_RE = re.compile(
    r"\b(heart\s+rate|pulse\s+rate|blood\s+volume\s+pulse|\bbvp\b|blood\s+pressure|"
    r"respiratory\s+rate|breathing\s+rate|oxygen\s+saturation|\bspo2\b|vital\s+sign|"
    r"heart\s+rate\s+variability|\bhrv\b|photoplethysmogra|cardiopulmonary|cardiac\s+pulse|"
    r"atrial\s+fibrillation|pulse\s+transit\s+time)\b",
    re.I,
)

NON_CAMERA_SENSING_RE = re.compile(
    r"\b(mmwave|millimeter[- ]wave|fmcw|uwb\s+radar|radar[- ]based|wi-?fi|csi\s+sensing|"
    r"rf\s+sensing|radio[- ]frequency|acoustic\s+sensing|sonar|ultrasonic|stethoscope|"
    r"smartwatch|wrist[- ]worn|finger[- ]clip|earbud|smart\s+ring|wearable\s+ppg|contact\s+ppg)\b",
    re.I,
)

JUNK_REPO_RE = re.compile(
    r"(?:^|[\s/_\-.])(awesome|paper[-_ ]?list|papers[-_ ]?list|reading[-_ ]?list|"
    r"paper[-_ ]?reading|curated[-_ ]?list|papers[-_ ]?with[-_ ]?code|"
    r"paper[-_ ]?collection|must[-_ ]?read|accepted[-_ ]?papers|survey|literature[-_ ]?review|"
    r"course|homework|assignment|workshop|challenge[-_ ]?202|unofficial|"
    r"project[-_ ]?page|github\.io|publications|homepage|website|rppg[-_ ]?toolbox)(?:$|[\s/_\-.])",
    re.I,
)

JUNK_README_HEAD_RE = re.compile(
    r"(?:a\s+curated\s+list|awesome\s+list|list\s+of\s+(?:[\w\-]+\s+){0,4}papers|"
    r"collection\s+of\s+(?:[\w\-]+\s+){0,4}papers|accepted\s+papers\s+(?:at|in|of|for)|"
    r"reading\s+list\s+for|papers\s+published\s+(?:at|in))",
    re.I,
)

BAD_PDF_HOSTS = (
    "pmc.ncbi.nlm.nih.gov",
    "europepmc.org/backend",
    "academic.oup.com",
    "openreview.net",
    "biorxiv.org/content",
    "medrxiv.org/content",
    "ieeexplore.ieee.org",
    "sciencedirect.com",
    "dl.acm.org",
    "onlinelibrary.wiley.com",
    "nature.com/articles/",
    "opg.optica.org",
    "openaccess.thecvf.com",
    "link.springer.com",
    "tandfonline.com",
    "journals.sagepub.com",
    "science.org",
    "cell.com",
    "pnas.org",
    "ojs.aaai.org",
)


def is_rppg_paper(title: str, text: str = "") -> bool:
    """Strict rPPG / camera-based contactless vital-sign relevance check."""
    t = html.unescape(title or "").strip()
    if not t or len(t) < 14:
        return False
    if core.REJECT_TITLE_RE.search(t) or RPPG_REJECT_TITLE_RE.search(t):
        return False
    blob = f"{t}\n{text[:3000]}"
    # Reject papers whose primary subject is deepfake/forgery/anti-spoofing
    if re.search(r"\b(deepfake|face\s+forgery|anti-?spoofing|presentation\s+attack)\b", t, re.I):
        return False
    if RPPG_DIRECT_RE.search(t):
        return True
    if RPPG_DIRECT_RE.search(text[:2500]):
        # Guard against deepfake papers that merely mention rPPG in abstract
        if re.search(r"\b(deepfake|forgery|anti-?spoof|presentation\s+attack|liveness|synthetic\s+video|ai-generated)\b", t, re.I):
            return False
        # Guard against pure contact-PPG / radar papers that only cite rPPG in passing
        if NON_CAMERA_SENSING_RE.search(t) and not RPPG_MODALITY_RE.search(t):
            return False
        return True
    if RPPG_MODALITY_RE.search(blob) and RPPG_PHYSIO_RE.search(blob):
        if NON_CAMERA_SENSING_RE.search(t) and not RPPG_MODALITY_RE.search(t):
            return False
        return True
    return False


# ---------------------------------------------------------------------------
# 4. Venue & Year Parsing (Authoritative + Strict 2025/2026 Enforcement)
# ---------------------------------------------------------------------------
def extract_years_from_text(text: str) -> list[int]:
    years: list[int] = []
    for m in YEAR_4_RE.finditer(text):
        y = int(m.group(1))
        if 2010 <= y <= 2029:
            years.append(y)
    for m in YEAR_SHORT_RE.finditer(text):
        y = 2000 + int(m.group(1))
        years.append(y)
    return years


def extract_doi_year(doi: str) -> int | None:
    if not doi:
        return None
    m = re.search(r"[./](202[0-9])[./]", doi)
    return int(m.group(1)) if m else None


def map_doi_to_venue(doi: str) -> str:
    d = (doi or "").strip().lower()
    for pref, canon in DOI_PREFIX_TO_VENUE:
        if d.startswith(pref):
            return canon
    return ""


def map_venue_name(raw_name: str, issns: list[str] | None = None, doi: str = "") -> str:
    """Authoritative canonicalization for Crossref/EuropePMC/BibTeX journal/container titles."""
    s = html.unescape(raw_name or "").strip()
    if s and BAD_TRACK_RE.search(s):
        return ""
    if s and FALSE_VENUE_CTX_RE.search(s):
        return ""
    # 1. ISSNs are ultra-authoritative
    for issn in (issns or []):
        ic = issn.strip().upper()
        if ic in ISSN_TO_VENUE:
            return ISSN_TO_VENUE[ic]
    # 2. Exact container title match
    if s:
        if s in core.VENUE_TIERS:
            return s
        low = re.sub(r"\s+", " ", s.lower()).strip()
        low_clean = re.sub(r"[^a-z0-9&:\-/\s]+", "", low).strip()
        low_sp = re.sub(r"[^a-z0-9]+", " ", low).strip()
        for key in (low, low_clean, low_sp):
            if key in EXACT_VENUE_MAP:
                return EXACT_VENUE_MAP[key]
        # 3. Substring container match (for proceedings like "2025 IEEE/CVF Conference on ...")
        for pat, canon in CONTAINER_SUBSTRING_MAP:
            if pat.search(s):
                return canon
    # 4. DOI prefix fallback (only if container wasn't a workshop/false venue)
    if doi:
        v = map_doi_to_venue(doi)
        if v:
            return v
    return ""


def _match_venue_in_clause(clause: str) -> tuple[str, bool, re.Match[str]] | None:
    if FALSE_VENUE_CTX_RE.search(clause):
        # Allow if another genuine top venue also appears, only skip overlapping false venue
        pass
    for vname, is_conf, pat in VENUE_SPECS:
        m = pat.search(clause)
        if not m:
            continue
        bad_m = FALSE_VENUE_CTX_RE.search(clause)
        if bad_m and (bad_m.start() <= m.end() and m.start() <= bad_m.end()):
            continue
        return vname, is_conf, m
    return None


def parse_arxiv_venue_and_year(
    comment: str,
    journal_ref: str,
    published: str,
    updated: str,
    doi: str = "",
) -> tuple[str, int, str, bool]:
    """Parse arXiv comment + journal_ref for 2025/2026 venue in core.VENUE_TIERS.

    Returns (venue, pub_year, proof, hard_reject).
    hard_reject=True means arXiv metadata explicitly states a non-2025/2026 venue
    (e.g. 2024 or 2027 like AAAI-27) or a workshop/challenge/non-target venue so
    we should NOT rescue it via fuzzy fallbacks.
    """
    co = " ".join((comment or "").split())
    jr = " ".join((journal_ref or "").split())
    pub_y = int(published[:4]) if published and len(published) >= 4 and published[:4].isdigit() else 0
    upd_y = int(updated[:4]) if updated and len(updated) >= 4 and updated[:4].isdigit() else 0

    # Check if comment/jref explicitly declares acceptance/publication in <=2024 or >=2027
    combined = f"{jr}\n{co}"
    if combined.strip():
        comb_no_url = re.sub(r"https?://\S+", " ", combined)
        # Hard reject explicit workshop/challenge papers (e.g. CVPRW, CVPM, RePSS)
        if BAD_TRACK_RE.search(comb_no_url):
            return "", 0, "", True
        # Hard reject explicit acceptance/publication in 2027 or <=2024 (e.g. "Accepted to AAAI-27", "CVPR 2024")
        all_ys = extract_years_from_text(comb_no_url)
        if all_ys and not any(y in (2025, 2026) for y in all_ys):
            if POS_STATUS_RE.search(comb_no_url) or _match_venue_in_clause(comb_no_url) or FALSE_VENUE_CTX_RE.search(comb_no_url):
                return "", 0, "", True

    # 1. Authoritative journal_ref check
    if jr and not BAD_TRACK_RE.search(jr) and not NEG_STATUS_RE.search(jr):
        mv = _match_venue_in_clause(jr)
        if mv:
            vname, is_conf, _ = mv
            jr_years = extract_years_from_text(jr)
            valid_ys = [y for y in jr_years if y in (2025, 2026)]
            bad_ys = [y for y in jr_years if y not in (2025, 2026)]
            if valid_ys and not bad_ys:
                return vname, max(valid_ys), f"arxiv_jr:{jr[:90]}", False
            if bad_ys:
                return "", 0, "", True
            if not jr_years and not is_conf:
                co_years = extract_years_from_text(co)
                if any(y not in (2025, 2026) for y in co_years):
                    return "", 0, "", True
                if co_years:
                    return vname, max(co_years), f"arxiv_jr+co:{jr[:80]}", False
                dy = extract_doi_year(doi)
                if dy in (2025, 2026):
                    return vname, dy, f"arxiv_jr+doi:{jr[:80]}", False
                if dy and dy not in (2025, 2026):
                    return "", 0, "", True
                if pub_y in (2025, 2026) and upd_y in (2025, 2026):
                    return vname, upd_y, f"arxiv_jr+2526:{jr[:80]}", False

    # 2. Comment clause-by-clause check
    if not co:
        return "", 0, "", False

    co_no_urls = re.sub(r"https?://\S+", " ", co)
    clauses = [c.strip() for c in re.split(r"(?:\.(?:\s+|$)|[;\n]+)", co_no_urls) if c.strip()]
    whole_has_neg = bool(NEG_STATUS_RE.search(co_no_urls))
    whole_has_preprint = bool(re.search(r"\bpreprint\b", co_no_urls, re.I))

    for clause in clauses:
        if BAD_TRACK_RE.search(clause) or NEG_STATUS_RE.search(clause):
            continue
        mv = _match_venue_in_clause(clause)
        if not mv:
            continue
        vname, is_conf, _ = mv
        has_pos = bool(POS_STATUS_RE.search(clause))
        if not has_pos:
            if whole_has_neg or whole_has_preprint:
                continue
            if not is_conf and vname != "UbiComp/IMWUT":
                continue
            if not re.search(r"(?:202[56]|['’-]?2[56])\b", clause):
                continue
            if re.search(r"\b(review|submit|submission|target|draft|preprint|workshop|challenge|poster\s+(?:abstract|track)|demo\s+track|short\s+paper|abstract\s+only|extended\s+abstract)\b", co_no_urls, re.I):
                continue

        cl_years = extract_years_from_text(clause)
        if not cl_years:
            all_co_years = extract_years_from_text(co_no_urls)
            if any(y not in (2025, 2026) for y in all_co_years):
                return "", 0, "", True
            cl_years = all_co_years

        bad_ys = [y for y in cl_years if y not in (2025, 2026)]
        valid_ys = [y for y in cl_years if y in (2025, 2026)]
        if bad_ys:
            return "", 0, "", True
        if valid_ys:
            return vname, max(valid_ys), f"arxiv_co:{clause[:90]}", False

        if not is_conf and has_pos:
            dy = extract_doi_year(doi)
            if dy in (2025, 2026):
                return vname, dy, f"arxiv_co+doi:{clause[:80]}", False
            if dy and dy not in (2025, 2026):
                return "", 0, "", True
            if pub_y in (2025, 2026) and upd_y in (2025, 2026):
                return vname, upd_y, f"arxiv_co+2526:{clause[:80]}", False

    return "", 0, "", False


FAMOUS_BASELINES_RE = re.compile(
    r"\b(physnet|physformer|rhythmformer|rhythmmamba|contrast[- ]?phys|deepphys|ts[- ]?can|efficientphys|factorizephys|physmamba|codephys|physmle)\b",
    re.I,
)


def strip_readme_header_only(readme: str) -> str:
    """Keep ONLY the header/intro/abstract section of README before tables, model zoos, baselines, results, references."""
    m = re.search(
        r"\n#{1,3}\s+(?:acknowledg?ments?|references|related\s+work|baselines?|license|third[- ]party|credits|"
        r"models?|supported\s+models?|model\s+zoo|performance|results|comparison|benchmark|benchmarks|experiments|"
        r"leaderboard|evaluation|dataset\s+comparison)\b",
        readme[250:],
        re.I,
    )
    return readme[: 250 + m.start()] if m else readme


def extract_venue_year_from_readme_text(text: str, repo_name: str = "") -> tuple[str, int, str]:
    """Strict non-negated 2025/2026 top-venue extraction from README header/description ONLY.
    Never matches Markdown table rows or comparison lines citing another baseline paper!
    Decodes shields.io badge text (e.g. CVPR-2025) before stripping raw URLs.
    """
    if not text:
        return "", 0, ""
    head_only = strip_readme_header_only(text)
    # Unpack shields.io badge labels like https://img.shields.io/badge/CVPR-2025-blue -> " CVPR 2025 "
    def _unpack_badge(m: re.Match[str]) -> str:
        raw_b = urllib.parse.unquote(m.group(1)).replace("--", " ").replace("-", " ").replace("_", " ")
        return f" [{raw_b}] "
    head_only = re.sub(r"https?://img\.shields\.io/badge/([^\s)\"']+)", _unpack_badge, head_only, flags=re.I)
    clean = re.sub(r"https?://\S+", " ", head_only)
    repo_low = (repo_name or "").lower()
    repo_clean = re.sub(r"[^a-z0-9]", "", repo_low)
    first_heading = ""
    for ln in clean.splitlines()[:10]:
        if ln.strip().startswith("#"):
            first_heading = ln.strip().lower()
            break

    non_empty = 0
    for ln in clean.splitlines():
        s = ln.strip()
        if not s:
            continue
        non_empty += 1
        if non_empty > 35:
            break
        if len(s) < 6:
            continue
        # NEVER match Markdown table rows or divider lines!
        if s.startswith("|") or s.count("|") >= 2:
            continue
        if BAD_TRACK_RE.search(s) or NEG_STATUS_RE.search(s):
            continue
        # Guard against bullet lines listing another well-known baseline paper
        bm = FAMOUS_BASELINES_RE.search(s)
        if bm:
            bname = re.sub(r"[^a-z0-9]", "", bm.group(1).lower())
            if bname not in repo_clean and bname not in re.sub(r"[^a-z0-9]", "", first_heading):
                continue
        mv = _match_venue_in_clause(s)
        if not mv:
            continue
        vname, is_conf, m = mv
        ctx = s[max(0, m.start() - 80) : min(len(s), m.end() + 80)]
        if BAD_TRACK_RE.search(ctx) or NEG_STATUS_RE.search(ctx):
            continue
        ys = extract_years_from_text(ctx)
        if not ys:
            continue
        if any(y not in (2025, 2026) for y in ys):
            near = s[max(0, m.start() - 12) : min(len(s), m.end() + 20)]
            if any(y not in (2025, 2026) for y in extract_years_from_text(near)):
                continue
        valid_ys = [y for y in ys if y in (2025, 2026)]
        if not valid_ys:
            continue
        if not is_conf:
            has_strong = bool(
                POS_STATUS_RE.search(ctx)
                or re.search(r"[\[\(]\s*[^\]\)]{0,35}202[56]\s*[\]\)]", s)
                or re.search(r"img\.shields\.io|official\s+(?:code|implementation|repo|pytorch)|paper\s*:", s, re.I)
                or len(m.group(0)) >= 12
            )
            if not has_strong:
                continue
        return vname, max(valid_ys), ctx[:90]
    return "", 0, ""


def extract_bibtex_blocks(readme: str) -> list[dict[str, str]]:
    blocks: list[dict[str, str]] = []
    for m in re.finditer(r"@(article|inproceedings|conference|misc)\s*\{([^@]{40,2200})\}", readme, re.I | re.S):
        entry = m.group(2)
        rec: dict[str, str] = {"kind": m.group(1).lower(), "raw": m.group(0)}
        for field in ("title", "booktitle", "journal", "year", "doi", "eprint", "url"):
            fm = re.search(rf"\b{field}\s*=\s*(?:\{{\{{(.+?)\}}\}}|\{{([^}}]+)\}}|\"([^\"]+)\"|(\d{{4}}))", entry, re.I | re.S)
            if fm:
                val = next((g for g in fm.groups() if g is not None), "")
                val = re.sub(r"[{}]+", "", val)
                val = re.sub(r"\s+", " ", val).strip()
                rec[field] = val
        blocks.append(rec)
    return blocks


def extract_venue_year_from_bibtex(blocks: list[dict[str, str]], repo_name: str, desc: str) -> tuple[str, int, str, str]:
    repo_clean = re.sub(r"[^a-z0-9]", "", repo_name.lower())
    desc_words = core.distinctive_title_words(desc)
    for b in blocks[:3]:
        y_str = (b.get("year") or "").strip()
        if y_str not in ("2025", "2026"):
            continue
        btitle = b.get("title") or ""
        bvenue_raw = b.get("journal") or b.get("booktitle") or ""
        bdoi = (b.get("doi") or "").strip().lower()
        if not bvenue_raw or BAD_TRACK_RE.search(bvenue_raw) or NEG_STATUS_RE.search(bvenue_raw):
            continue
        v = map_venue_name(bvenue_raw, doi=bdoi)
        if not v:
            v, _, _ = extract_venue_year_from_readme_text(f"Published in {bvenue_raw} {y_str}")
        if not v:
            continue
        if len(blocks) > 1 and btitle:
            bt_clean = re.sub(r"[^a-z0-9]", "", btitle.lower())
            bt_words = core.distinctive_title_words(btitle)
            if not ((len(repo_clean) >= 4 and repo_clean in bt_clean) or len(bt_words & desc_words) >= 1 or b is blocks[0]):
                continue
        return v, int(y_str), btitle, bdoi
    return "", 0, "", ""


# ---------------------------------------------------------------------------
# 5. Crossref, Europe PMC, Unpaywall, bioRxiv, and arXiv Clients
# ---------------------------------------------------------------------------
def extract_crossref_year(item: dict[str, Any]) -> int:
    """Authoritative publication year from Crossref record, guarding against 2024 conf indexed in 2025."""
    ct = " ".join(item.get("container-title") or [])
    ev = str((item.get("event") or {}).get("name") or "")
    # For conference proceedings, year in container-title/event is authoritative!
    if item.get("type") == "proceedings-article":
        cy = extract_years_from_text(f"{ct} {ev}")
        if cy:
            if any(y < 2025 or y > 2026 for y in cy) and not any(y in (2025, 2026) for y in cy):
                return cy[0]
            if any(y in (2025, 2026) for y in cy):
                return max(y for y in cy if y in (2025, 2026))
    for key in ("published-print", "published", "published-online", "issued"):
        dp = (item.get(key) or {}).get("date-parts")
        if dp and dp[0] and dp[0][0]:
            return int(dp[0][0])
    return 0


def crossref_by_doi(doi: str) -> dict[str, Any] | None:
    d = (doi or "").strip().lower()
    if not d.startswith("10."):
        return None
    _pace(_CR_LOCK, _LAST_CR, CR_GAP)
    url = f"https://api.crossref.org/works/{urllib.parse.quote(d, safe='/')}?mailto=bmebench@example.org"
    res = http_get_json(url, timeout=20, retries=3)
    if isinstance(res, dict) and isinstance(res.get("message"), dict):
        return res["message"]
    return None


def titles_strictly_match(t1: str, t2: str) -> bool:
    n1 = core.norm_title(t1)
    n2 = core.norm_title(t2)
    if not n1 or not n2:
        return False
    if n1 == n2:
        return True
    if len(n1) >= 24 and len(n2) >= 24 and (n1 in n2 or n2 in n1):
        # Guard against short subset false positive (e.g. "Part II" or "Supplementary")
        shorter, longer = (n1, n2) if len(n1) <= len(n2) else (n2, n1)
        if len(shorter) / len(longer) >= 0.78:
            return True
    w1 = core.distinctive_title_words(t1)
    w2 = core.distinctive_title_words(t2)
    if not w1 or not w2:
        return False
    inter = w1 & w2
    union = w1 | w2
    jacc = len(inter) / max(1, len(union))
    return (jacc >= 0.78 and len(inter) >= 3) or (jacc >= 0.68 and len(inter) >= 5)


def crossref_verify_by_title(title: str) -> tuple[str, int, str, str, bool]:
    """Query Crossref by exact paper title.

    Returns (venue, pub_year, doi, proof, conflict_bad_year).
    conflict_bad_year=True if Crossref shows this exact paper was published in <=2024 or >=2027
    at a real published venue (excluding arXiv/bioRxiv/medRxiv preprints).
    """
    if not title or len(title) < 14:
        return "", 0, "", "", False
    _pace(_CR_LOCK, _LAST_CR, CR_GAP)
    params = urllib.parse.urlencode({
        "query.title": title[:220],
        "rows": "6",
        "select": "DOI,title,container-title,ISSN,published,published-print,published-online,issued,type,event",
        "mailto": "bmebench@example.org",
    })
    res = http_get_json(f"https://api.crossref.org/works?{params}", timeout=22, retries=3)
    if not isinstance(res, dict):
        return "", 0, "", "", False
    items = (res.get("message") or {}).get("items") or []

    conflict_bad = False
    for it in items:
        cr_titles = it.get("title") or []
        cr_title = html.unescape(cr_titles[0]).strip() if cr_titles else ""
        if not titles_strictly_match(title, cr_title):
            continue
        cr_doi = (it.get("DOI") or "").strip().lower()
        # Skip preprint DOIs (arXiv, bioRxiv/medRxiv, SSRN, ResearchSquare, TechRxiv)
        if any(cr_doi.startswith(p) for p in ("10.48550/", "10.1101/", "10.2139/", "10.21203/", "10.36227/", "10.31219/")):
            continue
        if it.get("type") in ("posted-content", "dataset", "component"):
            continue
        ct = " ".join(it.get("container-title") or [])
        issns = it.get("ISSN") or []
        yr = extract_crossref_year(it)
        v = map_venue_name(ct, issns=issns, doi=cr_doi)
        if v:
            if yr in (2025, 2026):
                return v, yr, cr_doi, f"crossref_title:{ct[:70]}", False
            if yr and (yr < 2025 or yr > 2026):
                conflict_bad = True
        else:
            # Published in a non-target venue in <=2024? Mark conflict only if <=2024
            if ct and yr and yr < 2025:
                conflict_bad = True
    return "", 0, "", "", conflict_bad


def unpaywall_pdf_urls(doi: str) -> list[str]:
    d = (doi or "").strip().lower()
    if not d.startswith("10."):
        return []
    _pace(_UPW_LOCK, _LAST_UPW, UPW_GAP)
    url = f"https://api.unpaywall.org/v2/{urllib.parse.quote(d, safe='/')}?email=bmebench@example.org"
    res = http_get_json(url, timeout=16, retries=2)
    if not isinstance(res, dict):
        return []
    out: list[str] = []
    for loc in res.get("oa_locations") or []:
        if not isinstance(loc, dict):
            continue
        for k in ("url_for_pdf", "url_for_landing_page"):
            u = (loc.get(k) or "").strip()
            if not u:
                continue
            m = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5})", u)
            if m:
                au = f"https://arxiv.org/pdf/{m.group(1)}.pdf"
                if au not in out:
                    out.insert(0, au)
            elif k == "url_for_pdf" and u not in out:
                out.append(u)
    return out


def biorxiv_published_info(server: str, doi: str) -> dict[str, Any]:
    _pace(_BX_LOCK, _LAST_BX, BX_GAP)
    url = f"https://api.biorxiv.org/pubs/{server}/{doi}"
    res = http_get_json(url, timeout=16, retries=2)
    if isinstance(res, dict):
        col = res.get("collection") or []
        if col and isinstance(col[0], dict):
            return col[0]
    return {}


def fetch_arxiv_api_page(
    search_query: str,
    start: int = 0,
    max_results: int = 200,
    sort_by: str = "submittedDate",
) -> tuple[int, list[dict[str, Any]]]:
    params = urllib.parse.urlencode({
        "search_query": search_query,
        "start": start,
        "max_results": max_results,
        "sortBy": sort_by,
        "sortOrder": "descending",
    })
    url = f"https://export.arxiv.org/api/query?{params}"

    data: bytes | None = None
    for attempt in range(5):
        _pace(_ARXIV_API_LOCK, _LAST_ARXIV_API, ARXIV_API_GAP)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": POLITE_UA})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            break
        except urllib.error.HTTPError as e:
            backoff = min(90.0, 12.0 * (2 ** attempt)) if e.code in (429, 500, 502, 503, 504) else 5.0
            log(f"arXiv API HTTP {e.code} attempt={attempt+1} start={start}; sleeping {backoff:.0f}s")
            time.sleep(backoff)
        except Exception as e:
            backoff = min(60.0, 8.0 * (attempt + 1))
            log(f"arXiv API err ({type(e).__name__}: {e}) attempt={attempt+1}; sleeping {backoff:.0f}s")
            time.sleep(backoff)

    if not data:
        return 0, []

    try:
        root = ET.fromstring(data)
    except Exception as e:
        log(f"arXiv XML parse error: {e}")
        return 0, []

    total = int(root.findtext("os:totalResults", "0", ARXIV_NS) or "0")
    entries: list[dict[str, Any]] = []
    for entry in root.findall("a:entry", ARXIV_NS):
        raw_id = (entry.findtext("a:id", "", ARXIV_NS) or "").strip()
        m_id = re.search(r"/abs/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?|[a-z\-]+/[0-9]+(?:v\d+)?)", raw_id)
        if not m_id:
            continue
        aid_ver = m_id.group(1)
        aid = re.sub(r"v\d+$", "", aid_ver)
        title = " ".join((entry.findtext("a:title", "", ARXIV_NS) or "").split())
        abstract = " ".join((entry.findtext("a:summary", "", ARXIV_NS) or "").split())
        comment = " ".join((entry.findtext("ax:comment", "", ARXIV_NS) or "").split())
        jref = " ".join((entry.findtext("ax:journal_ref", "", ARXIV_NS) or "").split())
        doi = (entry.findtext("ax:doi", "", ARXIV_NS) or "").strip().lower()
        if doi.startswith("10.48550/"):
            doi = ""
        published = (entry.findtext("a:published", "", ARXIV_NS) or "").strip()
        updated = (entry.findtext("a:updated", "", ARXIV_NS) or "").strip()
        entries.append({
            "arxiv_id": aid,
            "title": html.unescape(title),
            "abstract": html.unescape(abstract),
            "comment": html.unescape(comment),
            "journal_ref": html.unescape(jref),
            "doi": doi,
            "published": published,
            "updated": updated,
            "pdf_url": f"https://arxiv.org/pdf/{aid}.pdf",
        })
    return total, entries


def datacite_search_arxiv(query_str: str, page_size: int = 50, page_num: int = 1) -> tuple[int, list[dict[str, Any]]]:
    """Fast lightweight DataCite REST API lookup for arXiv DOIs (prefix=10.48550) — zero export.arxiv.org calls!"""
    _pace(_DC_LOCK, _LAST_DC, DC_GAP)
    params = urllib.parse.urlencode({
        "prefix": "10.48550",
        "query": query_str,
        "page[size]": str(min(page_size, 100)),
        "page[number]": str(page_num),
    })
    url = f"https://api.datacite.org/dois?{params}"
    res = http_get_json(url, timeout=9, retries=1)
    if not isinstance(res, dict):
        return 0, []
    total = int((res.get("meta") or {}).get("total") or 0)
    out: list[dict[str, Any]] = []
    for it in res.get("data") or []:
        attrs = it.get("attributes") or {}
        raw_doi = str(attrs.get("doi") or "").strip().lower()
        m = re.search(r"10\.48550/arxiv\.([0-9]{4}\.[0-9]{4,5})", raw_doi)
        if not m:
            continue
        aid = m.group(1)
        titles = attrs.get("titles") or []
        t = html.unescape(str(titles[0].get("title") or "")).strip() if titles and isinstance(titles[0], dict) else ""
        if not t:
            continue
        pub_y = int(attrs.get("publicationYear") or 0)
        descs = attrs.get("descriptions") or []
        ab = ""
        for d in descs:
            if isinstance(d, dict) and d.get("description"):
                ab = html.unescape(str(d["description"])).strip()
                break
        out.append({
            "arxiv_id": aid,
            "title": " ".join(t.split()),
            "abstract": " ".join(ab.split())[:1800],
            "pub_year_dc": pub_y,
            "pdf_url": f"https://arxiv.org/pdf/{aid}.pdf",
        })
    return total, out


def arxiv_lookup_by_title(title: str, cache: dict[str, dict[str, Any] | None], cache_lock: threading.Lock) -> dict[str, Any] | None:
    """Zero-429 arXiv exact-title resolver via DataCite API (prefix=10.48550) + arxiv.org/abs HTML!
    Completely avoids export.arxiv.org API rate limits.
    """
    nt = core.norm_title(title)
    if not nt or len(nt) < 14:
        return None
    with cache_lock:
        if nt in cache:
            return cache[nt]

    words = [
        w for w in re.findall(r"[A-Za-z0-9]{3,}", title)
        if w.lower() not in ("the", "and", "for", "with", "from", "via", "using", "based", "into", "over", "under", "through", "toward", "towards")
    ]
    if len(words) < 2:
        with cache_lock:
            cache[nt] = None
        return None

    queries_to_try: list[str] = []
    ac = core.extract_acronym(title)
    if ac and len(ac) >= 4:
        # Pair acronym with 1 distinctive word for precision
        extra = [w for w in words if w.lower() != ac.lower()]
        if extra:
            queries_to_try.append(f'titles.title:"{ac}" AND titles.title:"{extra[0]}"')
        else:
            queries_to_try.append(f'titles.title:"{ac}"')
    longest = sorted(dict.fromkeys(words), key=lambda w: -len(w))[:4]
    queries_to_try.append(" AND ".join(f'titles.title:"{w}"' for w in longest))

    matched = None
    for q in queries_to_try[:1]:
        _, rows = datacite_search_arxiv(q, page_size=8, page_num=1)
        for r in rows:
            if titles_strictly_match(title, r["title"]):
                # Enrich with arxiv.org/abs/<id> HTML (not 429'd!) for comment/jref/doi/abstract
                ax = fetch_arxiv_abs_meta(r["arxiv_id"])
                matched = {
                    "arxiv_id": r["arxiv_id"],
                    "title": ax.get("title") or r["title"],
                    "abstract": ax.get("abstract") or r["abstract"],
                    "comment": ax.get("comment", ""),
                    "journal_ref": ax.get("journal_ref", ""),
                    "doi": ax.get("doi", ""),
                    "pdf_url": r["pdf_url"],
                }
                break
        if matched:
            break

    with cache_lock:
        cache[nt] = matched
    return matched


def fetch_arxiv_abs_meta(aid: str) -> dict[str, Any]:
    """Fast metadata scrape from https://arxiv.org/abs/<aid> (no search API quota)."""
    _pace(_ARXIV_ABS_LOCK, _LAST_ARXIV_ABS, ARXIV_ABS_GAP)
    raw = http_get_bytes(f"https://arxiv.org/abs/{aid}", headers={"User-Agent": core.UA}, timeout=16, retries=2)
    if not raw:
        return {}
    body = raw.decode("utf-8", errors="ignore")
    meta: dict[str, Any] = {"arxiv_id": aid, "pdf_url": f"https://arxiv.org/pdf/{aid}.pdf"}
    m = re.search(r'<meta\s+name="citation_title"\s+content="([^"]+)"', body)
    if m:
        meta["title"] = html.unescape(m.group(1)).strip()
    m = re.search(r'<meta\s+name="citation_date"\s+content="([^"]+)"', body)
    if m:
        meta["date"] = m.group(1).strip()
        ym = re.match(r"(\d{4})", meta["date"])
        if ym:
            meta["arxiv_year"] = int(ym.group(1))
    m = re.search(r'<td\s+class="tablecell\s+comments[^"]*">(.*?)</td>', body, re.S)
    if m:
        meta["comment"] = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", m.group(1))).split())
    m = re.search(r'<td\s+class="tablecell\s+jref[^"]*">(.*?)</td>', body, re.S)
    if m:
        meta["journal_ref"] = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", m.group(1))).split())
    m = re.search(r'<td\s+class="tablecell\s+arxivid[^"]*">.*?doi\.org/(10\.[^"\s<]+)', body, re.S)
    if not m:
        m = re.search(r'<meta\s+name="citation_doi"\s+content="([^"]+)"', body)
    if m:
        d = html.unescape(m.group(1)).strip().lower()
        if not d.startswith("10.48550/"):
            meta["doi"] = d
    m = re.search(r'<blockquote\s+class="abstract[^"]*">(.*?)</blockquote>', body, re.S)
    if m:
        ab = html.unescape(re.sub(r"<[^>]+>", " ", m.group(1)))
        ab = re.sub(r"^\s*Abstract:\s*", "", ab, flags=re.I)
        meta["abstract"] = " ".join(ab.split())[:1800]
    return meta


# ---------------------------------------------------------------------------
# 6. Repo URL Extraction, Raw README Fetching & Working PDF Selection
# ---------------------------------------------------------------------------
REPO_URL_RE = re.compile(
    r"(?:https?://(?:www\.)?)?(github\.com|gitlab\.com)/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)",
    re.I,
)


def extract_repo_urls(*texts: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for t in texts:
        if not t:
            continue
        cleaned = re.sub(r"https?://(github|gitlab)\.com/\s+", r"https://\1.com/", t, flags=re.I)
        for m in REPO_URL_RE.finditer(cleaned):
            nr = core.norm_repo(f"https://{m.group(1)}/{m.group(2)}/{m.group(3)}")
            if not nr or nr in seen:
                continue
            mm = re.match(r"https://(?:github|gitlab)\.com/([^/]+)/([^/]+)$", nr)
            if not mm:
                continue
            owner, repo = mm.group(1), mm.group(2)
            if owner in core.BLOCKED_OWNERS or f"{owner}/{repo}" in core.BLOCKED_REPOS:
                continue
            if repo in ("issues", "pull", "pulls", "releases", "wiki", "blob", "tree", "commit", "archive", "docs"):
                continue
            if JUNK_REPO_RE.search(repo):
                continue
            seen.add(nr)
            out.append(nr)
    return out


def fetch_raw_readme_from_repo_url(repo_url: str, default_branch: str = "") -> str:
    m = re.match(r"https://github\.com/([^/]+)/([^/]+)$", repo_url, re.I)
    if not m:
        return ""
    full_name = f"{m.group(1)}/{m.group(2)}"
    branches = [default_branch] if default_branch else ["main", "master"]
    for br in branches:
        for fname in ("README.md", "readme.md", "Readme.md", "README.rst"):
            url = f"https://raw.githubusercontent.com/{full_name}/{br}/{fname}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": core.UA})
                with urllib.request.urlopen(req, timeout=10) as r:
                    data = r.read(160_000)
                    if data:
                        return data.decode("utf-8", errors="ignore")
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    continue
                return ""
            except Exception:
                return ""
    return ""


def strip_readme_tail(readme: str) -> str:
    m = re.search(
        r"\n#{1,3}\s+(?:acknowledg?ments?|references|related\s+work|baselines?|license|third[- ]party|credits)\b",
        readme[400:],
        re.I,
    )
    return readme[: 400 + m.start()] if m else readme


def extract_readme_identifiers(readme: str, desc: str, homepage: str) -> dict[str, Any]:
    main_readme = strip_readme_tail(readme)
    head_readme = strip_readme_header_only(main_readme)
    # Remove Markdown table lines before extracting own arXiv/DOI links so baseline comparison tables never pollute!
    non_table_head = "\n".join(ln for ln in head_readme.splitlines() if not (ln.strip().startswith("|") or ln.count("|") >= 2))
    # Also include BibTeX citation section at bottom for own DOI/eprint
    bib_sec = ""
    bm = re.search(r"\n#{1,3}\s+(?:citation|bibtex|cite)\b(.*)", readme, re.I | re.S)
    if bm:
        bib_sec = bm.group(1)[:2500]
    top_blob = f"{desc}\n{homepage}\n{non_table_head[:7500]}\n{bib_sec}"

    arxiv_ids: list[str] = []
    seen_ax: set[str] = set()
    for m in re.finditer(r"(?:arxiv\.org/(?:abs|pdf|html)/|arXiv[:\s]+)([0-9]{4}\.[0-9]{4,5})(?:v\d+)?", top_blob, re.I):
        aid = m.group(1)
        if aid in seen_ax:
            continue
        before = top_blob[max(0, m.start() - 150) : m.start()].lower()
        if re.search(r"\b(baseline|based on|adapted from|built on|built upon|inspired by|code from|borrowed from|backbone|pretrained on)\b", before):
            continue
        seen_ax.add(aid)
        arxiv_ids.append(aid)

    bx_dois: list[tuple[str, str]] = []
    seen_bx: set[str] = set()
    for m in re.finditer(r"(biorxiv|medrxiv)\.org/content/(10\.1101/[0-9]{4}\.[0-9]{2}\.[0-9]{2}\.[0-9]{5,7})", top_blob, re.I):
        srv = m.group(1).lower()
        d = m.group(2).rstrip(".")
        if d not in seen_bx:
            seen_bx.add(d)
            bx_dois.append((srv, d))

    dois: list[str] = []
    seen_doi: set[str] = set()

    def add_doi(raw_d: str) -> None:
        d = urllib.parse.unquote(raw_d).strip().rstrip(".,;:)]}'\"/\\")
        d = re.sub(r"(?:/pdf|/full|/abstract|/epdf|\.pdf)$", "", d, flags=re.I)
        dlow = d.lower()
        if not dlow.startswith("10.") or "/" not in dlow:
            return
        if dlow.startswith("10.48550/arxiv."):
            aid = dlow.split("arxiv.", 1)[1].split("v")[0]
            if re.match(r"^[0-9]{4}\.[0-9]{4,5}$", aid) and aid not in seen_ax:
                seen_ax.add(aid)
                arxiv_ids.append(aid)
            return
        if any(dlow.startswith(p) for p in ("10.5281/", "10.6084/", "10.5061/", "10.17605/", "10.1101/20")):
            return
        if dlow not in seen_doi:
            seen_doi.add(dlow)
            dois.append(dlow)

    for m in re.finditer(r"(?:doi\.org/|doi[:\s=]+)(10\.\d{4,9}/[^\s\)\]\}\"'<>]+)", top_blob, re.I):
        before = top_blob[max(0, m.start() - 120) : m.start()].lower()
        if re.search(r"\b(baseline|based on|adapted from|built upon)\b", before):
            continue
        add_doi(m.group(1))
    for m in re.finditer(r"nature\.com/articles/([a-z0-9\-]{8,40})", top_blob, re.I):
        add_doi(f"10.1038/{m.group(1)}")
    for m in re.finditer(r"dl\.acm\.org/doi/(?:abs/|pdf/)?(10\.1145/[^\s\)\]\}\"'<>]+)", top_blob, re.I):
        add_doi(m.group(1))

    pdf_urls: list[str] = []
    seen_pdf: set[str] = set()
    for m in re.finditer(r"https?://[^\s\)\]\}\"'<>]+\.pdf(?:\?[^\s\)\]\}\"'<>]*)?", top_blob, re.I):
        u = m.group(0).rstrip(".,;:)]}'\"")
        gm = re.match(r"https?://github\.com/([^/]+/[^/]+)/blob/(.+\.pdf)$", u, re.I)
        if gm:
            u = f"https://raw.githubusercontent.com/{gm.group(1)}/{gm.group(2)}"
        if u not in seen_pdf:
            seen_pdf.add(u)
            pdf_urls.append(u)

    heading_title = ""
    for ln in main_readme.splitlines()[:25]:
        s = ln.strip()
        if s.startswith("#"):
            t = re.sub(r"^#+\s*", "", s)
            t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
            t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
            t = re.sub(r"<[^>]+>", "", t)
            t = re.sub(r"^\[[^\]]{2,40}\]\s*", "", t)
            t = re.sub(r"\s+", " ", t).strip(" :-–—|*")
            if len(t) >= 16 and not re.match(r"^(table of contents|overview|introduction|installation|abstract|news|updates)$", t, re.I):
                heading_title = t
                break
    # Fallback: extract quoted or bold paper title from "Official implementation of '...'" in first 15 lines
    if not heading_title:
        top15 = "\n".join(main_readme.splitlines()[:15])
        qm = re.search(
            r'(?:official\s+(?:code|implementation|repository|pytorch)|paper\s*:?|code\s+for|implementation\s+of)[^\n]{0,40}?(?:"([^"\n]{18,220})"|\*\*([^\*\n]{18,220})\*\*|\[([^\]]{18,220})\])',
            top15,
            re.I,
        )
        if qm:
            cand_t = next((g for g in qm.groups() if g), "").strip(" .:-*")
            if len(cand_t) >= 18:
                heading_title = cand_t
    if not heading_title and len(desc) >= 24:
        heading_title = re.sub(r"^\[[^\]]{2,35}\]\s*", "", desc).strip()

    return {
        "arxiv_ids": arxiv_ids[:4],
        "arxiv_total": len(arxiv_ids),
        "bx_dois": bx_dois[:3],
        "dois": dois[:4],
        "doi_total": len(dois),
        "pdf_urls": pdf_urls[:5],
        "heading_title": heading_title,
        "main_readme": main_readme,
    }


def pick_working_pdf_url(urls: list[str]) -> str:
    dedup: list[str] = []
    seen: set[str] = set()
    for u in urls:
        nu = core.normalize_pdf_url(u)
        if not nu or not nu.startswith("http") or nu in seen:
            continue
        low = nu.lower()
        if any(bad in low for bad in BAD_PDF_HOSTS):
            continue
        if re.search(r"(supplement|appendix|poster|slides|presentation|brochure|flyer|curriculum|resume)", low):
            continue
        seen.add(nu)
        dedup.append(nu)

    def prio(u: str) -> int:
        low = u.lower()
        if "arxiv.org/pdf/" in low:
            return 0
        if "raw.githubusercontent.com/" in low:
            return 1
        if "ojs.aaai.org/" in low or "proceedings.mlr.press/" in low or "researchsquare.com/" in low:
            return 2
        if "hal.science/" in low or "zenodo.org/" in low or "osf.io/" in low:
            return 3
        return 4

    dedup.sort(key=prio)
    for u in dedup[:5]:
        if "arxiv.org/pdf/" in u.lower():
            return u
        try:
            req = urllib.request.Request(
                u,
                headers={"User-Agent": core.UA, "Accept": "application/pdf,*/*", "Range": "bytes=0-1023"},
            )
            with urllib.request.urlopen(req, timeout=12) as r:
                head = r.read(128)
                if b"%PDF-" in head:
                    return u
        except Exception:
            continue
    return ""


def title_matches_repo(title: str, repo_name: str, desc: str, readme_head: str) -> bool:
    """Check title strictly against repo's OWN identity (name, description, top 1000 chars of README)."""
    if not title:
        return False
    blob = f"{repo_name} {desc} {readme_head[:1000]}".lower()
    blob_clean = re.sub(r"[^a-z0-9]+", " ", blob)
    nt = core.norm_title(title)
    if len(nt) >= 18 and nt[:30] in blob_clean:
        return True
    ac = core.extract_acronym(title)
    repo_clean = re.sub(r"[^a-z0-9]", "", repo_name.lower())
    if ac and len(ac) >= 3 and (ac in repo_clean or re.search(rf"\b{re.escape(ac)}\b", blob)):
        return True
    dw = core.distinctive_title_words(title)
    hits = sum(1 for w in dw if re.search(rf"\b{re.escape(w)}\b", blob_clean))
    return hits >= 3 or (hits >= 2 and hits / max(1, len(dw)) >= 0.45)


def fetch_repo_root_pdfs(full_name: str, gh_token: str) -> list[str]:
    """Check repo root directory via GitHub Contents API for a committed paper PDF."""
    url = f"https://api.github.com/repos/{full_name}/contents"
    headers = dict(core.GH_HEADERS)
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"
    res = http_get_json(url, headers=headers, timeout=14, retries=1)
    if not isinstance(res, list):
        return []
    out: list[str] = []
    for item in res:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        name = str(item.get("name") or "").lower()
        dl = str(item.get("download_url") or "")
        if name.endswith(".pdf") and dl and not re.search(r"(supp|appendix|poster|slides|license|readme)", name):
            out.append(dl)
    return out


# ---------------------------------------------------------------------------
# 7. Shared Stats & Atomic Verification Harness
# ---------------------------------------------------------------------------
class Stats:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.c: Counter[str] = Counter()
        self.by_venue: Counter[str] = Counter()
        self.by_year: Counter[str] = Counter()
        self.by_channel: Counter[str] = Counter()
        self.seeds: list[dict[str, Any]] = []
        self.verified_venue_no_repo: list[dict[str, Any]] = []

    def inc(self, key: str, n: int = 1) -> None:
        with self.lock:
            self.c[key] += n

    def add_seed(self, rec: dict[str, Any], subchannel: str, proof: str) -> None:
        with self.lock:
            self.c["verified_seeds"] += 1
            self.by_venue[rec["venue"]] += 1
            self.by_year[str(rec["pub_year"])] += 1
            self.by_channel[subchannel] += 1
            self.seeds.append({
                "slug": rec["slug"],
                "title": rec["title"],
                "venue": rec["venue"],
                "venue_tier": rec["venue_tier"],
                "pub_year": rec["pub_year"],
                "doi": rec.get("doi", ""),
                "paper_url": rec["paper_url"],
                "repo_url": rec["repo_url"],
                "pdf_pages": rec["pdf_pages"],
                "n_code_files": rec["n_code_files"],
                "hint_theme": rec.get("hint_theme", HINT_THEME),
                "subchannel": subchannel,
                "venue_proof": proof,
                "verify_reason": rec.get("verify_reason", ""),
            })


def verify_candidate_record(
    cand_info: dict[str, Any],
    stats: Stats,
    dedup_lock: threading.Lock,
    local_seen_repos: set[str],
    local_seen_titles: set[str],
    inflight_titles: set[str],
    dry_run: bool = False,
) -> dict[str, Any] | None:
    title = html.unescape(str(cand_info.get("title") or "")).strip()
    venue = str(cand_info.get("venue") or "").strip()
    pub_year = int(cand_info.get("pub_year") or 0)
    doi = str(cand_info.get("doi") or "").strip().lower()
    pdf_url = str(cand_info.get("pdf_url") or "").strip()
    hint_repos = list(cand_info.get("hint_repos") or [])
    abstract = str(cand_info.get("abstract") or "")
    subchannel = str(cand_info.get("subchannel") or "unknown")
    proof = str(cand_info.get("venue_proof") or "")

    if pub_year not in (2025, 2026) or venue not in core.VENUE_TIERS:
        return None
    if not is_rppg_paper(title, abstract):
        stats.inc("skip_non_rppg_final")
        return None
    if not pdf_url:
        stats.inc("skip_no_pdf_final")
        return None

    nt = core.norm_title(title)
    with dedup_lock:
        if nt in local_seen_titles or nt in inflight_titles:
            stats.inc("skip_dedup_title")
            return None
        if hint_repos and all(core.norm_repo(r) in local_seen_repos for r in hint_repos):
            stats.inc("skip_dedup_repo")
            return None
        inflight_titles.add(nt)

    try:
        try:
            with CANDIDATES_DUMP.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps({
                    "title": title, "venue": venue, "pub_year": pub_year,
                    "doi": doi, "pdf_url": pdf_url, "hint_repos": hint_repos,
                    "subchannel": subchannel, "venue_proof": proof,
                }, ensure_ascii=False) + "\n")
        except Exception:
            pass

        if dry_run:
            stats.inc("dry_run_candidates")
            log(f"[DRY-RUN] ({subchannel}) {venue} {pub_year} | {title[:70]} | pdf={pdf_url[:65]} | repos={hint_repos[:2]} | proof={proof}")
            return None

        stats.inc("verify_attempted")
        cand = {
            "title": title,
            "venue": venue,
            "pub_year": pub_year,
            "pdf_url": pdf_url,
            "doi": doi,
            "hint_repos": hint_repos,
            "hint_theme": HINT_THEME,
            "abstract": abstract,
        }
        with dedup_lock:
            snap_repos = set(local_seen_repos)
            snap_titles = set(local_seen_titles)

        rec = core.verify_and_store_seed(cand, SOURCE_CHANNEL, snap_repos, snap_titles)
        if rec:
            with dedup_lock:
                local_seen_repos.add(core.norm_repo(rec["repo_url"]))
                local_seen_titles.add(core.norm_title(rec["title"]))
            stats.add_seed(rec, subchannel, proof)
            log(
                f"VERIFIED [{stats.c['verified_seeds']}] ({subchannel}) {rec['venue']} ({rec['pub_year']}) "
                f"| pages={rec['pdf_pages']} code={rec['n_code_files']} | {rec['repo_url']} "
                f"| proof={proof} | {rec['title'][:70]}"
            )
            return rec
        else:
            stats.inc("verify_rejected_core")
            with stats.lock:
                stats.verified_venue_no_repo.append({
                    "title": title, "venue": venue, "pub_year": pub_year,
                    "doi": doi, "pdf_url": pdf_url, "hint_repos": hint_repos,
                    "subchannel": subchannel, "venue_proof": proof,
                })
            return None
    finally:
        with dedup_lock:
            inflight_titles.discard(nt)


# ---------------------------------------------------------------------------
# 8. CHANNEL A — arXiv Targeted rPPG Discovery (2025 & 2026)
# ---------------------------------------------------------------------------
ARXIV_RPPG_QUERIES: list[tuple[str, str, int, int]] = [
    # (label, query, max_pages, page_size)
    ("arxiv_rppg", "all:rPPG", 2, 150),
    ("arxiv_remote_ppg", 'all:"remote photoplethysmography"', 2, 150),
    ("arxiv_remote_physio", 'all:"remote physiological"', 2, 100),
    ("arxiv_ippg", 'all:"imaging photoplethysmography" OR all:iPPG', 1, 150),
    (
        "arxiv_camera_vital",
        '(all:"camera-based" OR all:"video-based" OR all:"non-contact" OR all:"contactless") '
        'AND (all:"heart rate" OR all:"vital sign" OR all:"blood pressure" OR all:"photoplethysmography" OR all:"respiratory rate")',
        2,
        150,
    ),
    (
        "arxiv_facial_video_vital",
        '(all:"facial video" OR all:"face video" OR all:"RGB video") '
        'AND (all:"heart rate" OR all:"blood pressure" OR all:"physiological" OR all:"vital" OR all:"respiratory" OR all:"PPG" OR all:"pulse")',
        1,
        150,
    ),
    (
        "arxiv_bvp_pulse",
        'all:"blood volume pulse" OR (all:"pulse wave" AND all:video AND (all:face OR all:facial OR all:skin))',
        1,
        150,
    ),
    (
        "arxiv_noncontact_physio",
        '(all:"non-contact" OR all:"contactless") AND (all:"physiological measurement" OR all:"physiological sensing" OR all:"pulse rate" OR all:"SpO2")',
        1,
        150,
    ),
]


def run_channel_a_arxiv(
    stats: Stats,
    dedup_lock: threading.Lock,
    local_seen_repos: set[str],
    local_seen_titles: set[str],
    inflight_titles: set[str],
    workers: int,
    dry_run: bool,
) -> None:
    log("=== [Channel A] arXiv Targeted rPPG Discovery (2025-2026) ===")
    unique_entries: dict[str, dict[str, Any]] = {}

    for label, query, max_pages, page_size in ARXIV_RPPG_QUERIES:
        fetched = 0
        for page in range(max_pages):
            start = page * page_size
            total, rows = fetch_arxiv_api_page(query, start=start, max_results=page_size, sort_by="submittedDate")
            stats.inc("chA_arxiv_api_calls")
            fetched += len(rows)
            stop_old = False
            for r in rows:
                pub_date = r.get("published") or ""
                if pub_date and pub_date < "2023-06-01":
                    stop_old = True
                    continue
                aid = r["arxiv_id"]
                if aid not in unique_entries:
                    unique_entries[aid] = r
            if len(rows) < page_size or start + len(rows) >= total or stop_old:
                break
        log(f"[Channel A] {label}: fetched={fetched} unique_rppg_pool={len(unique_entries)}")

    # Filter to rPPG-relevant entries
    rppg_entries = [e for e in unique_entries.values() if is_rppg_paper(e["title"], e["abstract"])]
    stats.inc("chA_rppg_relevant_entries", len(rppg_entries))
    log(f"[Channel A] Filtered to {len(rppg_entries)} rPPG-relevant arXiv entries (from {len(unique_entries)} unique 2023-06+)")

    def resolve_and_verify_arxiv(entry: dict[str, Any]) -> None:
        title = entry["title"]
        abstract = entry["abstract"]
        comment = entry["comment"]
        jref = entry["journal_ref"]
        doi = entry["doi"]
        hint_repos = extract_repo_urls(abstract, comment)

        # Step 1: Parse arXiv comment / journal_ref
        venue, pub_year, proof, hard_reject = parse_arxiv_venue_and_year(
            comment, jref, entry["published"], entry["updated"], doi=doi
        )
        if hard_reject:
            stats.inc("chA_hard_reject_year_or_workshop")
            return

        # Step 2: If arXiv has a publisher DOI, verify on Crossref (authoritative!)
        if not venue and doi:
            cr = crossref_by_doi(doi)
            if cr:
                ct = " ".join(cr.get("container-title") or [])
                issns = cr.get("ISSN") or []
                yr = extract_crossref_year(cr)
                v = map_venue_name(ct, issns=issns, doi=doi)
                if v and yr in (2025, 2026):
                    venue, pub_year, proof = v, yr, f"chA_cr_doi:{ct[:70]}"
                elif yr and (yr < 2025 or yr > 2026):
                    stats.inc("chA_cr_doi_bad_year")
                    return

        # Step 3: If no venue yet, cross-check Crossref by exact title!
        if not venue:
            cv, cy, cdoi, cproof, conflict_bad = crossref_verify_by_title(title)
            if conflict_bad:
                stats.inc("chA_cr_title_bad_year")
                return
            if cv and cy in (2025, 2026):
                venue, pub_year, proof = cv, cy, f"chA_{cproof}"
                if cdoi and not doi:
                    doi = cdoi

        # Step 4: If hint_repos exist, check README both for Companion/Workshop rejection AND for missing venue proof!
        if hint_repos:
            pub_yr_ax = int(entry["published"][:4]) if entry["published"][:4].isdigit() else 0
            for ru in hint_repos[:2]:
                rm = fetch_raw_readme_from_repo_url(ru)
                if not rm or JUNK_README_HEAD_RE.search(rm[:1200]):
                    continue
                # Guard: if arXiv comment gave a conference (e.g. "UbiComp 25") but README reveals Companion/Workshop -> reject!
                if venue and BAD_TRACK_RE.search(rm[:700]):
                    stats.inc("chA_readme_reveals_workshop_or_companion")
                    return
                if not venue and pub_yr_ax >= 2024:
                    bibs = extract_bibtex_blocks(rm)
                    repo_name = ru.rsplit("/", 1)[-1]
                    bv, by, _, bdoi = extract_venue_year_from_bibtex(bibs, repo_name, title)
                    if bv and by in (2025, 2026):
                        venue, pub_year, proof = bv, by, f"chA_readme_bib:{bv} {by}"
                        if bdoi and not doi:
                            doi = bdoi
                        break
                    rv, ry, ev = extract_venue_year_from_readme_text(rm[:4500], repo_name=repo_name)
                    if rv and ry in (2025, 2026):
                        venue, pub_year, proof = rv, ry, f"chA_readme_hdr:{ev}"
                        break

        if not venue or pub_year not in (2025, 2026):
            stats.inc("chA_unaccepted_or_other_venue")
            return

        stats.inc("chA_venue_matched")
        verify_candidate_record(
            {
                "title": title,
                "venue": venue,
                "pub_year": pub_year,
                "doi": doi,
                "pdf_url": entry["pdf_url"],
                "hint_repos": hint_repos,
                "abstract": abstract,
                "subchannel": "chA_arxiv",
                "venue_proof": proof,
            },
            stats, dedup_lock, local_seen_repos, local_seen_titles, inflight_titles, dry_run=dry_run,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(resolve_and_verify_arxiv, e) for e in rppg_entries]
        for f in concurrent.futures.as_completed(futs):
            try:
                f.result()
            except Exception as exc:
                stats.inc("chA_exceptions")
                log(f"[Channel A] worker exception: {exc}")

    log(f"=== [Channel A] Complete | venue_matched={stats.c['chA_venue_matched']} verified_total={stats.c['verified_seeds']} ===")


# ---------------------------------------------------------------------------
# 9. CHANNEL C — Europe PMC rPPG Discovery (2025 & 2026)
# ---------------------------------------------------------------------------
EPMC_QUERIES: list[tuple[str, str, int]] = [
    ("epmc_rppg_gh", '("rPPG" OR "remote photoplethysmography") AND (PUB_YEAR:2025 OR PUB_YEAR:2026) AND ("github.com" OR "gitlab.com")', 3),
    ("epmc_rppg_all", '("rPPG" OR "remote photoplethysmography" OR "imaging photoplethysmography" OR "remote physiological") AND (PUB_YEAR:2025 OR PUB_YEAR:2026)', 6),
    ("epmc_camera_vital_gh", '("camera-based" OR "video-based" OR "facial video") AND ("heart rate" OR "blood pressure" OR "vital signs" OR "photoplethysmography") AND (PUB_YEAR:2025 OR PUB_YEAR:2026) AND ("github.com" OR "gitlab.com")', 3),
]


def fetch_epmc_fulltext_repos(pmcid: str) -> list[str]:
    if not pmcid:
        return []
    _pace(_EPMC_LOCK, _LAST_EPMC, EPMC_GAP)
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
    raw = http_get_bytes(url, timeout=22, retries=2)
    if not raw:
        return []
    txt = raw.decode("utf-8", errors="ignore")
    return extract_repo_urls(txt)


def run_channel_c_epmc(
    stats: Stats,
    dedup_lock: threading.Lock,
    local_seen_repos: set[str],
    local_seen_titles: set[str],
    inflight_titles: set[str],
    arxiv_title_cache: dict[str, dict[str, Any] | None],
    arxiv_cache_lock: threading.Lock,
    workers: int,
    dry_run: bool,
) -> None:
    log("=== [Channel C] Europe PMC rPPG Discovery (2025-2026) ===")
    seen_keys: set[str] = set()
    matched_records: list[dict[str, Any]] = []

    for label, query, max_pages in EPMC_QUERIES:
        cursor = "*"
        fetched = 0
        for _ in range(max_pages):
            _pace(_EPMC_LOCK, _LAST_EPMC, EPMC_GAP)
            url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode({
                "query": query,
                "format": "json",
                "pageSize": "100",
                "resultType": "core",
                "cursorMark": cursor,
            })
            data = http_get_json(url, timeout=25, retries=3)
            if not isinstance(data, dict):
                break
            results = (data.get("resultList") or {}).get("result") or []
            fetched += len(results)
            for r in results:
                yr_s = str(r.get("pubYear") or "").strip()
                if yr_s not in ("2025", "2026"):
                    continue
                pub_year = int(yr_s)
                title = html.unescape(str(r.get("title") or "")).strip().rstrip(".")
                abstract = html.unescape(str(r.get("abstractText") or "")).strip()
                doi = str(r.get("doi") or "").strip().lower()
                pmcid = str(r.get("pmcid") or "").strip()
                jinfo = (r.get("journalInfo") or {}).get("journal") or {}
                jtitle = str(jinfo.get("title") or r.get("journalTitle") or "").strip()
                issns = [x for x in [jinfo.get("issn"), jinfo.get("essn")] if x]

                # Reject reviews/editorials by pubType
                pub_types = [str(x).lower() for x in ((r.get("pubTypeList") or {}).get("pubType") or [])]
                if any(pt in ("review", "editorial", "comment", "letter", "erratum", "retraction", "news") for pt in pub_types):
                    continue

                venue = map_venue_name(jtitle, issns=issns, doi=doi)
                if not venue:
                    continue
                if not is_rppg_paper(title, abstract):
                    continue

                nt = core.norm_title(title)
                if nt in seen_keys:
                    continue
                seen_keys.add(nt)
                matched_records.append({
                    "title": title,
                    "abstract": abstract,
                    "venue": venue,
                    "pub_year": pub_year,
                    "doi": doi,
                    "pmcid": pmcid,
                    "jtitle": jtitle,
                })
            next_cursor = data.get("nextCursorMark")
            if not results or not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor
        log(f"[Channel C] {label}: fetched={fetched} cum_top_venue_rppg={len(matched_records)}")

    stats.inc("chC_top_venue_rppg", len(matched_records))

    def resolve_and_verify_epmc(rec: dict[str, Any]) -> None:
        title = rec["title"]
        nt = core.norm_title(title)
        with dedup_lock:
            if nt in local_seen_titles:
                stats.inc("chC_skip_already_verified")
                return

        hint_repos = extract_repo_urls(rec["abstract"])
        if rec["pmcid"]:
            for u in fetch_epmc_fulltext_repos(rec["pmcid"]):
                if u not in hint_repos:
                    hint_repos.append(u)

        pdf_cands: list[str] = []
        # 1. Check repo READMEs for arXiv or direct PDF
        for ru in hint_repos[:3]:
            rm = fetch_raw_readme_from_repo_url(ru)
            if rm:
                rids = extract_readme_identifiers(rm, "", "")
                for aid in rids["arxiv_ids"]:
                    pdf_cands.append(f"https://arxiv.org/pdf/{aid}.pdf")
                pdf_cands.extend(rids["pdf_urls"])

        # 2. Check Unpaywall by DOI
        if rec["doi"] and not any("arxiv.org/pdf/" in u for u in pdf_cands):
            pdf_cands.extend(unpaywall_pdf_urls(rec["doi"]))

        # 3. Check paced arXiv title lookup
        pdf_url = pick_working_pdf_url(pdf_cands)
        if not pdf_url:
            ax = arxiv_lookup_by_title(title, arxiv_title_cache, arxiv_cache_lock)
            if ax:
                pdf_url = ax["pdf_url"]
                for u in extract_repo_urls(ax.get("abstract", ""), ax.get("comment", "")):
                    if u not in hint_repos:
                        hint_repos.append(u)

        if not pdf_url:
            stats.inc("chC_no_downloadable_pdf")
            return

        verify_candidate_record(
            {
                "title": title,
                "venue": rec["venue"],
                "pub_year": rec["pub_year"],
                "doi": rec["doi"],
                "pdf_url": pdf_url,
                "hint_repos": hint_repos,
                "abstract": rec["abstract"],
                "subchannel": "chC_epmc",
                "venue_proof": f"epmc:{rec['jtitle'][:70]}",
            },
            stats, dedup_lock, local_seen_repos, local_seen_titles, inflight_titles, dry_run=dry_run,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 4)) as pool:
        futs = [pool.submit(resolve_and_verify_epmc, rec) for rec in matched_records]
        for f in concurrent.futures.as_completed(futs):
            try:
                f.result()
            except Exception as exc:
                stats.inc("chC_exceptions")
                log(f"[Channel C] worker exception: {exc}")

    log(f"=== [Channel C] Complete | top_venue_rppg={len(matched_records)} verified_total={stats.c['verified_seeds']} ===")


# ---------------------------------------------------------------------------
# 10. CHANNEL D — Crossref Direct Top-Venue rPPG Sweep (2025 & 2026)
# ---------------------------------------------------------------------------
RPPG_CORE_ISSNS = [
    "0162-8828", "1939-3539",  # IEEE TPAMI
    "1057-7149", "1941-0042",  # IEEE TIP
    "1536-1233", "1558-0660",  # IEEE TMC
    "0018-9294", "1558-2531",  # IEEE TBME
    "2168-2194", "2168-2208",  # IEEE JBHI
    "0278-0062", "1558-254X",  # IEEE TMI
    "2474-9567",               # UbiComp/IMWUT
    "2156-7085",               # Biomedical Optics Express
    "2334-2536",               # Optica
    "2398-6352",               # npj Digital Medicine
    "2041-1723",               # Nature Communications
    "2157-846X",               # Nature Biomedical Engineering
    "2374-3468", "2159-5399",  # AAAI
]


def run_channel_d_crossref(
    stats: Stats,
    dedup_lock: threading.Lock,
    local_seen_repos: set[str],
    local_seen_titles: set[str],
    inflight_titles: set[str],
    arxiv_title_cache: dict[str, dict[str, Any] | None],
    arxiv_cache_lock: threading.Lock,
    workers: int,
    dry_run: bool,
) -> None:
    log("=== [Channel D] Crossref Direct Top-Venue rPPG Sweep (2025-2026) ===")
    issn_filter = ",".join(f"issn:{x}" for x in RPPG_CORE_ISSNS)
    cr_queries: list[tuple[str, dict[str, str]]] = [
        (
            "cr_top_issns_rppg",
            {
                "query": '"remote photoplethysmography" rPPG',
                "filter": f"{issn_filter},from-pub-date:2025-01-01,until-pub-date:2026-12-31",
                "rows": "120",
                "select": "DOI,title,container-title,ISSN,published,published-print,published-online,issued,type,event,link",
                "mailto": "bmebench@example.org",
            },
        ),
        (
            "cr_top_issns_remote_physio",
            {
                "query": '"remote physiological" OR "camera-based heart rate" OR "video-based heart rate"',
                "filter": f"{issn_filter},from-pub-date:2025-01-01,until-pub-date:2026-12-31",
                "rows": "80",
                "select": "DOI,title,container-title,ISSN,published,published-print,published-online,issued,type,event,link",
                "mailto": "bmebench@example.org",
            },
        ),
        (
            "cr_proceedings_rppg",
            {
                "query": '"remote photoplethysmography" rPPG',
                "filter": "type:proceedings-article,from-pub-date:2025-01-01,until-pub-date:2026-12-31",
                "rows": "150",
                "select": "DOI,title,container-title,ISSN,published,published-print,published-online,issued,type,event,link",
                "mailto": "bmebench@example.org",
            },
        ),
        (
            "cr_proceedings_remote_physio",
            {
                "query": '"remote physiological measurement" OR "remote physiological sensing" OR "camera-based vital"',
                "filter": "type:proceedings-article,from-pub-date:2025-01-01,until-pub-date:2026-12-31",
                "rows": "100",
                "select": "DOI,title,container-title,ISSN,published,published-print,published-online,issued,type,event,link",
                "mailto": "bmebench@example.org",
            },
        ),
    ]

    matched_items: list[dict[str, Any]] = []
    seen_nt: set[str] = set()
    for label, params in cr_queries:
        _pace(_CR_LOCK, _LAST_CR, CR_GAP)
        url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
        data = http_get_json(url, timeout=30, retries=3)
        items = ((data or {}).get("message") or {}).get("items") or []
        added = 0
        for it in items:
            t_list = it.get("title") or []
            title = html.unescape(t_list[0]).strip() if t_list else ""
            if not is_rppg_paper(title, ""):
                continue
            ct = " ".join(it.get("container-title") or [])
            issns = it.get("ISSN") or []
            doi = (it.get("DOI") or "").strip().lower()
            yr = extract_crossref_year(it)
            if yr not in (2025, 2026):
                continue
            venue = map_venue_name(ct, issns=issns, doi=doi)
            if not venue:
                continue
            nt = core.norm_title(title)
            if nt in seen_nt:
                continue
            with dedup_lock:
                if nt in local_seen_titles:
                    continue
            seen_nt.add(nt)
            links = [l.get("URL") for l in (it.get("link") or []) if l.get("URL")]
            matched_items.append({
                "title": title, "venue": venue, "pub_year": yr,
                "doi": doi, "ct": ct, "links": links,
            })
            added += 1
        log(f"[Channel D] {label}: scanned={len(items)} new_rppg_top_venue={added} cum={len(matched_items)}")

    stats.inc("chD_top_venue_rppg", len(matched_items))

    # Cap Crossref->arXiv title lookups to stay polite (~60 max -> ~4 min worst case, most hit cache or Unpaywall!)
    def resolve_and_verify_cr(rec: dict[str, Any]) -> None:
        title = rec["title"]
        nt = core.norm_title(title)
        with dedup_lock:
            if nt in local_seen_titles:
                return

        pdf_cands: list[str] = list(rec["links"])
        if rec["doi"]:
            pdf_cands.extend(unpaywall_pdf_urls(rec["doi"]))
        pdf_url = pick_working_pdf_url(pdf_cands)

        hint_repos: list[str] = []
        abstract = ""
        if not pdf_url:
            ax = arxiv_lookup_by_title(title, arxiv_title_cache, arxiv_cache_lock)
            if ax:
                pdf_url = ax["pdf_url"]
                abstract = ax.get("abstract", "")
                hint_repos = extract_repo_urls(abstract, ax.get("comment", ""))

        if not pdf_url:
            stats.inc("chD_no_downloadable_pdf")
            return

        verify_candidate_record(
            {
                "title": title,
                "venue": rec["venue"],
                "pub_year": rec["pub_year"],
                "doi": rec["doi"],
                "pdf_url": pdf_url,
                "hint_repos": hint_repos,
                "abstract": abstract,
                "subchannel": "chD_crossref",
                "venue_proof": f"crossref_direct:{rec['ct'][:70]}",
            },
            stats, dedup_lock, local_seen_repos, local_seen_titles, inflight_titles, dry_run=dry_run,
        )

    # Prioritize conference papers and IEEE/Nature/BOE papers (most likely to have arXiv + GitHub!)
    def cr_prio(rec: dict[str, Any]) -> int:
        v = rec["venue"]
        if v in ("CVPR", "ICCV", "AAAI", "ACM MM", "NeurIPS", "ICML", "ICLR", "MICCAI", "ICRA", "UbiComp/IMWUT"):
            return 0
        if v in ("IEEE TPAMI", "IEEE TIP", "IEEE TMC", "IEEE TBME", "IEEE JBHI", "IEEE TMI"):
            return 1
        return 2

    matched_items.sort(key=cr_prio)
    capped = matched_items[:65]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, 4)) as pool:
        futs = [pool.submit(resolve_and_verify_cr, rec) for rec in capped]
        for f in concurrent.futures.as_completed(futs):
            try:
                f.result()
            except Exception as exc:
                stats.inc("chD_exceptions")
                log(f"[Channel D] worker exception: {exc}")

    log(f"=== [Channel D] Complete | processed={len(capped)}/{len(matched_items)} verified_total={stats.c['verified_seeds']} ===")


# ---------------------------------------------------------------------------
# 11. CHANNEL B — GitHub Targeted rPPG Discovery (2025 & 2026)
# ---------------------------------------------------------------------------
# (query_core, per_page, max_pages) — laser-focused 36 high-yield calls (~5.5 min)
GITHUB_RPPG_QUERIES: list[tuple[str, int, int]] = [
    ("rppg 2025 arxiv in:readme,description", 100, 1),
    ("rppg 2026 arxiv in:readme,description", 100, 1),
    ('"remote photoplethysmography" arxiv 2025 in:readme,description', 100, 1),
    ('"remote photoplethysmography" arxiv 2026 in:readme,description', 100, 1),
    ('"remote physiological" arxiv 2025 in:readme,description', 100, 1),
    ('"remote physiological" arxiv 2026 in:readme,description', 100, 1),
    ("rppg 2025 in:readme,description pushed:>=2025-01-01", 100, 3),
    ("rppg 2026 in:readme,description pushed:>=2025-06-01", 100, 3),
    ('"remote photoplethysmography" 2025 in:readme,description', 100, 2),
    ('"remote photoplethysmography" 2026 in:readme,description', 100, 2),
    ('"UBFC-rPPG" 2025 in:readme pushed:>=2025-01-01', 100, 1),
    ('"UBFC-rPPG" 2026 in:readme pushed:>=2025-06-01', 100, 1),
    ('"MMPD" rppg 2025 in:readme', 80, 1),
    ('"MMPD" rppg 2026 in:readme', 80, 1),
    ("rppg CVPR 2025 in:readme,description", 60, 1),
    ("rppg CVPR 2026 in:readme,description", 60, 1),
    ("rppg ICCV 2025 in:readme,description", 60, 1),
    ("rppg AAAI 2025 in:readme,description", 60, 1),
    ("rppg AAAI 2026 in:readme,description", 60, 1),
    ("rppg NeurIPS 2025 in:readme,description", 60, 1),
    ("rppg NeurIPS 2026 in:readme,description", 60, 1),
    ("rppg ICLR 2025 in:readme,description", 60, 1),
    ("rppg ICLR 2026 in:readme,description", 60, 1),
    ("rppg ICML 2025 in:readme,description", 60, 1),
    ('rppg "ACM MM" 2025 in:readme,description', 60, 1),
    ('rppg "ACM MM" 2026 in:readme,description', 60, 1),
    ("rppg JBHI 2025 in:readme,description", 60, 1),
    ("rppg TBME 2025 in:readme,description", 60, 1),
    ("rppg TBME 2026 in:readme,description", 60, 1),
    ("rppg TPAMI 2025 in:readme,description", 60, 1),
    ("rppg TIP 2025 in:readme,description", 60, 1),
    ('"video-based" "heart rate" 2025 in:readme,description', 60, 1),
    ('"video-based" "heart rate" 2026 in:readme,description', 60, 1),
    ('"blood volume pulse" 2025 in:readme,description', 60, 1),
    ('"blood volume pulse" 2026 in:readme,description', 60, 1),
    ('"camera-based" "vital signs" 2025 in:readme,description', 60, 1),
    ('"camera-based" "vital signs" 2026 in:readme,description', 60, 1),
    ('"camera-based" "blood pressure" 2026 in:readme,description', 60, 1),
]

PROLIFIC_RPPG_OWNERS = [
    "alex036225",
    "WJULYW",
    "xjtucsy",
    "zizheng-guo",
    "keke-nice",
    "KegangWangCCNU",
    "mcjacktang",
    "ZitongYu",
    "ubicomplab",
    "ziiho08",
    "facephys",
    "ksyegorov",
    "HeZhongTian-xjtu",
    "LuPaoPao",
    "ChH-Ying",
    "VUT-HFUT",
    "XieYiping66",
    "yuezijie",
    "eth-siplab",
    "fengqianiqan",
]


def github_search_repos(query_core: str, per_page: int, gh_token: str, page: int = 1) -> list[dict[str, Any]]:
    """Strict rate-limit-safe GitHub repository search (>=8.4s gap + X-RateLimit headers)."""
    full_q = f"{query_core} fork:false archived:false size:5..250000"
    url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode({
        "q": full_q,
        "per_page": min(per_page, 100),
        "page": page,
    })
    headers = dict(core.GH_HEADERS)
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"

    min_gap = 2.5 if gh_token else GH_SEARCH_GAP
    for attempt in range(6):
        _pace(_GH_SEARCH_LOCK, _LAST_GH_SEARCH, min_gap)
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=22) as r:
                rem = r.headers.get("X-RateLimit-Remaining")
                reset = r.headers.get("X-RateLimit-Reset")
                data = json.loads(r.read().decode("utf-8", errors="ignore"))
                items = data.get("items") or []
                total = data.get("total_count", 0)
                log(f"[Channel B] GH search ok: total={total} p={page} got={len(items)} rem={rem} | q={query_core}")
                if rem is not None and int(rem) <= 1 and reset and reset.isdigit():
                    sleep_s = max(4.0, min(75.0, int(reset) - time.time() + 3.0))
                    log(f"[Channel B] GH rate limit low (rem={rem}), sleeping {sleep_s:.1f}s")
                    time.sleep(sleep_s)
                return items
        except urllib.error.HTTPError as e:
            if e.code in (403, 429):
                reset = e.headers.get("X-RateLimit-Reset") if e.headers else None
                retry_after = e.headers.get("Retry-After") if e.headers else None
                if retry_after and retry_after.isdigit():
                    sleep_s = min(80.0, float(retry_after) + 3.0)
                elif reset and reset.isdigit():
                    sleep_s = max(10.0, min(80.0, int(reset) - time.time() + 3.0))
                else:
                    sleep_s = min(75.0, 18.0 * (attempt + 1))
                log(f"[Channel B] GH HTTP {e.code} attempt={attempt+1}, sleeping {sleep_s:.1f}s | q={query_core}")
                time.sleep(sleep_s)
                continue
            log(f"[Channel B] GH HTTP {e.code} fatal | q={query_core}")
            return []
        except Exception as e:
            log(f"[Channel B] GH err ({e}) attempt={attempt+1} | q={query_core}")
            time.sleep(6.0)
    return []


def fetch_owner_repos(owner: str, gh_token: str) -> list[dict[str, Any]]:
    """Fetch an owner/org's public repos via GitHub core API (separate 60/hr budget)."""
    url = f"https://api.github.com/users/{urllib.parse.quote(owner)}/repos?per_page=100&sort=updated"
    headers = dict(core.GH_HEADERS)
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"
    res = http_get_json(url, headers=headers, timeout=18, retries=2)
    return res if isinstance(res, list) else []


def run_channel_b_github(
    stats: Stats,
    dedup_lock: threading.Lock,
    local_seen_repos: set[str],
    local_seen_titles: set[str],
    inflight_titles: set[str],
    arxiv_title_cache: dict[str, dict[str, Any] | None],
    arxiv_cache_lock: threading.Lock,
    workers: int,
    dry_run: bool,
) -> None:
    log("=== [Channel B] GitHub Targeted rPPG Discovery (2025-2026) ===")
    gh_token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    dispatched: set[str] = set()

    def process_gh_repo(item: dict[str, Any]) -> None:
        full_name = item.get("full_name") or ""
        if "/" not in full_name:
            return
        owner, repo_name = full_name.split("/", 1)
        repo_url = core.norm_repo(f"https://github.com/{full_name}")
        if not repo_url:
            return
        if owner.lower() == repo_name.lower():
            return
        if owner.lower() in core.BLOCKED_OWNERS or full_name.lower() in core.BLOCKED_REPOS:
            return
        if item.get("fork") or item.get("archived"):
            return
        size_kb = int(item.get("size") or 0)
        if size_kb < 5 or size_kb > 250_000:
            return
        desc = str(item.get("description") or "").strip()
        homepage = str(item.get("homepage") or "").strip()
        if JUNK_REPO_RE.search(repo_name) or JUNK_REPO_RE.search(desc):
            stats.inc("chB_skip_junk_name")
            return

        with dedup_lock:
            if repo_url in local_seen_repos:
                stats.inc("chB_skip_seen_repo")
                return

        stats.inc("chB_readme_fetched")
        readme = fetch_raw_readme_from_repo_url(repo_url, item.get("default_branch") or "")
        if not readme or len(readme.strip()) < 60:
            return
        if JUNK_README_HEAD_RE.search(readme[:1200]):
            stats.inc("chB_skip_junk_readme")
            return

        # Must be rPPG-relevant!
        if not is_rppg_paper(f"{repo_name} {desc}" if len(desc) >= 14 else f"{repo_name} remote photoplethysmography", f"{desc}\n{readme[:3000]}"):
            # Check more carefully on full desc+readme top
            if not RPPG_DIRECT_RE.search(f"{repo_name} {desc} {readme[:3000]}") and not (
                RPPG_MODALITY_RE.search(f"{desc} {readme[:3000]}") and RPPG_PHYSIO_RE.search(f"{desc} {readme[:3000]}")
            ):
                stats.inc("chB_skip_non_rppg")
                return

        ids = extract_readme_identifiers(readme, desc, homepage)
        main_readme = ids["main_readme"]
        if ids["arxiv_total"] >= 8 or ids["doi_total"] >= 10:
            stats.inc("chB_skip_multipaper_hub")
            return
        # Check ONLY top 6 header/badge lines (NOT the abstract!) for workshop/companion/non-target own DOI
        top_header_lines = "\n".join(ln for ln in main_readme.splitlines()[:8] if not ln.strip().startswith("|"))
        if BAD_TRACK_RE.search(top_header_lines):
            stats.inc("chB_skip_workshop_or_companion")
            return
        if re.search(r"10\.1109/(?:tim|taffc|tcsvt|tmm|jiot|jsen|access)\.", top_header_lines, re.I):
            stats.inc("chB_skip_non_target_own_doi")
            return
        bibs = extract_bibtex_blocks(readme)

        venue = ""
        pub_year = 0
        proof = ""
        title = ""
        doi = ""
        abstract = ""
        pdf_cands: list[str] = list(ids["pdf_urls"])
        conflict_bad = False

        # Step 1: bioRxiv/medRxiv -> published journal
        for srv, bx_doi in ids["bx_dois"]:
            pub = biorxiv_published_info(srv, bx_doi)
            if pub:
                p_doi = (pub.get("published_doi") or "").strip().lower()
                p_jour = pub.get("published_journal") or ""
                p_date = pub.get("published_date") or ""
                ym = re.match(r"(\d{4})", p_date)
                p_yr = int(ym.group(1)) if ym else 0
                if p_yr and (p_yr < 2025 or p_yr > 2026):
                    conflict_bad = True
                    break
                v = map_venue_name(p_jour, doi=p_doi)
                if v and p_yr in (2025, 2026):
                    venue, pub_year, proof = v, p_yr, f"chB_biorxiv:{p_jour}"
                    doi = p_doi
                    title = html.unescape(pub.get("preprint_title") or "").strip()
                    break

        if conflict_bad:
            stats.inc("chB_reject_bad_year")
            return

        # Step 2: Publisher DOI -> Crossref
        for cand_doi in ids["dois"][:2]:
            cr = crossref_by_doi(cand_doi)
            if not cr:
                continue
            ct_t = html.unescape((cr.get("title") or [""])[0]).strip()
            if ct_t and not title_matches_repo(ct_t, repo_name, desc, main_readme):
                continue
            yr = extract_crossref_year(cr)
            if yr and (yr < 2025 or yr > 2026):
                conflict_bad = True
                break
            ct = " ".join(cr.get("container-title") or [])
            v = map_venue_name(ct, issns=cr.get("ISSN") or [], doi=cand_doi)
            if v and yr in (2025, 2026):
                venue, pub_year, proof = v, yr, f"chB_cr_doi:{ct[:70]}"
                doi = cand_doi
                if ct_t:
                    title = ct_t
                pdf_cands.extend(unpaywall_pdf_urls(cand_doi))
                break

        if conflict_bad:
            stats.inc("chB_reject_bad_year")
            return

        # Step 3: arXiv IDs in README -> arXiv HTML abs metadata
        matched_ax: dict[str, Any] = {}
        for aid in ids["arxiv_ids"][:2]:
            ax = fetch_arxiv_abs_meta(aid)
            if not ax or not ax.get("title"):
                continue
            if not title_matches_repo(ax["title"], repo_name, desc, main_readme):
                continue
            matched_ax = ax
            pdf_cands.insert(0, ax["pdf_url"])
            if not title:
                title = ax["title"]
            if ax.get("abstract"):
                abstract = ax["abstract"]
            ax_doi = ax.get("doi") or ""
            if ax_doi and not venue:
                cr = crossref_by_doi(ax_doi)
                if cr:
                    yr = extract_crossref_year(cr)
                    if yr and (yr < 2025 or yr > 2026):
                        conflict_bad = True
                        break
                    ct = " ".join(cr.get("container-title") or [])
                    v = map_venue_name(ct, issns=cr.get("ISSN") or [], doi=ax_doi)
                    if v and yr in (2025, 2026):
                        venue, pub_year, proof = v, yr, f"chB_ax_cr_doi:{ct[:70]}"
                        doi = ax_doi
            if not venue:
                av, ay, aproof, hrej = parse_arxiv_venue_and_year(
                    ax.get("comment", ""), ax.get("journal_ref", ""),
                    ax.get("date", ""), ax.get("date", ""), doi=ax_doi
                )
                if hrej:
                    conflict_bad = True
                    break
                if av and ay in (2025, 2026):
                    venue, pub_year, proof = av, ay, f"chB_{aproof}"
            break

        if conflict_bad:
            stats.inc("chB_reject_bad_year")
            return

        # Step 4: README BibTeX / Header
        if not venue:
            bv, by, bt, bdoi = extract_venue_year_from_bibtex(bibs, repo_name, desc)
            if bv and by in (2025, 2026):
                venue, pub_year, proof = bv, by, f"chB_readme_bib:{bv} {by}"
                if bt and not title:
                    title = bt
                if bdoi and not doi:
                    doi = bdoi

        if not venue:
            rv, ry, ev = extract_venue_year_from_readme_text(f"{desc}\n{main_readme[:4000]}", repo_name=repo_name)
            if rv and ry in (2025, 2026):
                venue, pub_year, proof = rv, ry, f"chB_readme_hdr:{ev}"

        # Pick best title
        if not title:
            for b in bibs[:2]:
                if b.get("title") and len(b["title"]) >= 16:
                    title = b["title"]
                    break
        if not title:
            title = ids["heading_title"]

        # Step 5: Cross-check Crossref by title (either to discover venue OR to ensure README didn't mislabel a <=2024/2027 paper!)
        if title and len(title) >= 16 and (not venue or proof.startswith("chB_readme_")):
            cv, cy, cdoi, cproof, cr_bad = crossref_verify_by_title(title)
            if cr_bad:
                stats.inc("chB_reject_cr_bad_year")
                return
            if cv and cy in (2025, 2026):
                venue, pub_year, proof = cv, cy, f"chB_{cproof}"
                if cdoi and not doi:
                    doi = cdoi

        if not venue or pub_year not in (2025, 2026) or venue not in core.VENUE_TIERS:
            stats.inc("chB_skip_no_2025_2026_venue")
            return

        if matched_ax and matched_ax.get("arxiv_year", 2025) < 2024 and proof.startswith("chB_readme_"):
            stats.inc("chB_reject_old_arxiv_readme_only")
            return

        if not title or not is_rppg_paper(title, f"{desc}\n{abstract}\n{main_readme[:2000]}"):
            stats.inc("chB_skip_non_rppg_title")
            return

        # Step 6: Resolve working PDF URL (Unpaywall / direct / repo-root PDF / paced arXiv title lookup)
        if doi and not any("arxiv.org/pdf/" in u for u in pdf_cands):
            pdf_cands.extend(unpaywall_pdf_urls(doi))
        pdf_url = pick_working_pdf_url(pdf_cands)
        if not pdf_url:
            ax = arxiv_lookup_by_title(title, arxiv_title_cache, arxiv_cache_lock)
            if ax:
                pdf_url = ax["pdf_url"]
                if not abstract:
                    abstract = ax.get("abstract", "")
        if not pdf_url:
            root_pdfs = fetch_repo_root_pdfs(full_name, gh_token)
            if root_pdfs:
                pdf_url = pick_working_pdf_url(root_pdfs)

        if not pdf_url:
            stats.inc("chB_skip_no_pdf")
            log(f"[Channel B] NO_PDF for verified {venue} ({pub_year}): {full_name} | {title[:70]}")
            return

        verify_candidate_record(
            {
                "title": title,
                "venue": venue,
                "pub_year": pub_year,
                "doi": doi,
                "pdf_url": pdf_url,
                "hint_repos": [repo_url],
                "abstract": abstract or desc,
                "subchannel": "chB_github",
                "venue_proof": proof,
            },
            stats, dedup_lock, local_seen_repos, local_seen_titles, inflight_titles, dry_run=dry_run,
        )

    futures: list[concurrent.futures.Future] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        # First scan known prolific rPPG lab owners (fast core API, zero search quota!)
        for owner in PROLIFIC_RPPG_OWNERS:
            owner_items = fetch_owner_repos(owner, gh_token)
            o_new = 0
            for item in owner_items:
                pushed = str(item.get("pushed_at") or "")
                if pushed and pushed < "2024-06-01":
                    continue
                fn = (item.get("full_name") or "").lower()
                if not fn or fn in dispatched:
                    continue
                dispatched.add(fn)
                o_new += 1
                stats.inc("chB_unique_repos")
                futures.append(pool.submit(process_gh_repo, item))
            if o_new:
                log(f"[Channel B-Labs] owner={owner} dispatched={o_new} unique={len(dispatched)}")

        for qi, (q_core, per_page, max_pages) in enumerate(GITHUB_RPPG_QUERIES, 1):
            if qi % 5 == 1 and qi > 1:
                r_disk, t_disk, _ = core.load_dedup_state()
                with dedup_lock:
                    local_seen_repos.update(r_disk)
                    local_seen_titles.update(t_disk)

            for pg in range(1, max_pages + 1):
                items = github_search_repos(q_core, per_page, gh_token, page=pg)
                stats.inc("chB_queries_run")
                new_cnt = 0
                for item in items:
                    fn = (item.get("full_name") or "").lower()
                    if not fn or fn in dispatched:
                        continue
                    dispatched.add(fn)
                    new_cnt += 1
                    stats.inc("chB_unique_repos")
                    futures.append(pool.submit(process_gh_repo, item))
                log(f"[Channel B] Query [{qi}/{len(GITHUB_RPPG_QUERIES)} p{pg}/{max_pages}] dispatched={new_cnt} unique={len(dispatched)} verified_total={stats.c['verified_seeds']}")
                if len(items) < per_page:
                    break

        log(f"[Channel B] Waiting for {len(futures)} repo verification tasks...")
        for f in concurrent.futures.as_completed(futures):
            try:
                f.result()
            except Exception as exc:
                stats.inc("chB_exceptions")
                log(f"[Channel B] worker exception: {exc}")

    log(f"=== [Channel B] Complete | unique_repos={len(dispatched)} verified_total={stats.c['verified_seeds']} ===")


# ---------------------------------------------------------------------------
# 12. CHANNEL E (Rescue) — Targeted GitHub Lookup for Venue-Verified rPPG
#     Papers Whose PDF Did Not Embed the Repo URL
# ---------------------------------------------------------------------------
def run_rescue_missing_repo(
    stats: Stats,
    dedup_lock: threading.Lock,
    local_seen_repos: set[str],
    local_seen_titles: set[str],
    inflight_titles: set[str],
    dry_run: bool,
) -> None:
    """For verified-venue 2025/2026 rPPG papers that had a working PDF but no repo in PDF,
    do a small capped number of targeted GitHub searches by acronym / distinctive title words."""
    gh_token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    with stats.lock:
        misses = list(stats.verified_venue_no_repo)

    # Filter to ones that weren't verified later by Channel B and had no hint_repos
    targets: list[dict[str, Any]] = []
    seen_nt: set[str] = set()
    for m in misses:
        nt = core.norm_title(m["title"])
        if nt in seen_nt:
            continue
        with dedup_lock:
            if nt in local_seen_titles:
                continue
        if m.get("hint_repos"):
            continue
        ac = core.extract_acronym(m["title"])
        dws = sorted(core.distinctive_title_words(m["title"]), key=lambda w: -len(w))
        if ac and len(ac) >= 4:
            q = f'"{ac}" rppg'
        elif len(dws) >= 2:
            q = f'{dws[0]} {dws[1]} rppg'
        else:
            continue
        seen_nt.add(nt)
        targets.append({**m, "rescue_q": q})

    targets = targets[:12]
    if not targets:
        return

    log(f"=== [Rescue] Searching GitHub for {len(targets)} venue-verified 2025-2026 rPPG papers missing PDF repo link ===")
    for t in targets:
        nt = core.norm_title(t["title"])
        with dedup_lock:
            if nt in local_seen_titles:
                continue
        items = github_search_repos(t["rescue_q"], 10, gh_token)
        found_repos: list[str] = []
        for it in items:
            fn = it.get("full_name") or ""
            if "/" not in fn or it.get("fork") or it.get("archived"):
                continue
            repo_url = core.norm_repo(f"https://github.com/{fn}")
            if not repo_url:
                continue
            _, rname = fn.split("/", 1)
            if JUNK_REPO_RE.search(rname):
                continue
            desc = str(it.get("description") or "")
            rm = fetch_raw_readme_from_repo_url(repo_url, it.get("default_branch") or "")
            if rm and title_matches_repo(t["title"], rname, desc, rm):
                found_repos.append(repo_url)
        if found_repos:
            verify_candidate_record(
                {
                    "title": t["title"],
                    "venue": t["venue"],
                    "pub_year": t["pub_year"],
                    "doi": t["doi"],
                    "pdf_url": t["pdf_url"],
                    "hint_repos": found_repos[:2],
                    "abstract": "",
                    "subchannel": "chE_rescue",
                    "venue_proof": t["venue_proof"],
                },
                stats, dedup_lock, local_seen_repos, local_seen_titles, inflight_titles, dry_run=dry_run,
            )


# ---------------------------------------------------------------------------
# 12b. CHANNEL G — DataCite arXiv Title Discovery (Zero export.arxiv.org!)
# ---------------------------------------------------------------------------
DATACITE_RPPG_QUERIES: list[tuple[str, str, int]] = [
    ("dc_rppg", 'titles.title:rPPG AND publicationYear:[2024 TO 2026]', 3),
    ("dc_remote_ppg", 'titles.title:"remote photoplethysmography" AND publicationYear:[2024 TO 2026]', 3),
    ("dc_remote_physio", 'titles.title:"remote physiological" AND publicationYear:[2024 TO 2026]', 2),
    ("dc_ippg", '(titles.title:"imaging photoplethysmography" OR titles.title:iPPG) AND publicationYear:[2024 TO 2026]', 1),
    ("dc_video_hr", 'titles.title:"heart rate" AND (titles.title:video OR titles.title:camera OR titles.title:facial OR titles.title:contactless) AND publicationYear:[2024 TO 2026]', 2),
    ("dc_video_bp", 'titles.title:"blood pressure" AND (titles.title:video OR titles.title:camera OR titles.title:facial OR titles.title:contactless) AND publicationYear:[2024 TO 2026]', 1),
    ("dc_video_vital", '(titles.title:"vital sign" OR titles.title:"vital signs" OR titles.title:"respiratory rate" OR titles.title:"pulse wave") AND (titles.title:video OR titles.title:camera OR titles.title:facial) AND publicationYear:[2024 TO 2026]', 2),
]


def run_channel_g_datacite(
    stats: Stats,
    dedup_lock: threading.Lock,
    local_seen_repos: set[str],
    local_seen_titles: set[str],
    inflight_titles: set[str],
    workers: int,
    dry_run: bool,
) -> None:
    log("=== [Channel G] DataCite arXiv Title Discovery (2024-2026, zero export.arxiv.org!) ===")
    unique_dc: dict[str, dict[str, Any]] = {}
    for label, q, max_pages in DATACITE_RPPG_QUERIES:
        got_tot = 0
        for pg in range(1, max_pages + 1):
            total, rows = datacite_search_arxiv(q, page_size=100, page_num=pg)
            got_tot += len(rows)
            for r in rows:
                aid = r["arxiv_id"]
                if aid not in unique_dc:
                    unique_dc[aid] = r
            if len(rows) < 100 or pg * 100 >= total:
                break
        log(f"[Channel G] {label}: fetched={got_tot} unique_dc={len(unique_dc)}")

    rppg_dc = [r for r in unique_dc.values() if is_rppg_paper(r["title"], r.get("abstract", ""))]
    stats.inc("chG_rppg_candidates", len(rppg_dc))
    log(f"[Channel G] Filtered to {len(rppg_dc)} rPPG arXiv papers via DataCite; inspecting abs HTML + Crossref...")

    def resolve_and_verify_dc(r: dict[str, Any]) -> None:
        title = r["title"]
        nt = core.norm_title(title)
        with dedup_lock:
            if nt in local_seen_titles:
                stats.inc("chG_skip_already_verified")
                return

        ax = fetch_arxiv_abs_meta(r["arxiv_id"])
        title = ax.get("title") or title
        abstract = ax.get("abstract") or r.get("abstract", "")
        comment = ax.get("comment", "")
        jref = ax.get("journal_ref", "")
        doi = ax.get("doi", "")
        date_s = ax.get("date", f"{r.get('pub_year_dc', 2025)}-01-01")
        hint_repos = extract_repo_urls(abstract, comment)

        venue, pub_year, proof, hard_reject = parse_arxiv_venue_and_year(comment, jref, date_s, date_s, doi=doi)
        if hard_reject:
            stats.inc("chG_hard_reject")
            return

        if not venue and doi:
            cr = crossref_by_doi(doi)
            if cr:
                ct = " ".join(cr.get("container-title") or [])
                yr = extract_crossref_year(cr)
                v = map_venue_name(ct, issns=cr.get("ISSN") or [], doi=doi)
                if v and yr in (2025, 2026):
                    venue, pub_year, proof = v, yr, f"chG_cr_doi:{ct[:70]}"
                elif yr and (yr < 2025 or yr > 2026):
                    return

        if not venue:
            cv, cy, cdoi, cproof, conflict_bad = crossref_verify_by_title(title)
            if conflict_bad:
                return
            if cv and cy in (2025, 2026):
                venue, pub_year, proof = cv, cy, f"chG_{cproof}"
                if cdoi and not doi:
                    doi = cdoi

        if hint_repos:
            for ru in hint_repos[:2]:
                rm = fetch_raw_readme_from_repo_url(ru)
                if not rm or JUNK_README_HEAD_RE.search(rm[:1200]):
                    continue
                if venue and BAD_TRACK_RE.search(rm[:700]):
                    return
                if not venue:
                    bibs = extract_bibtex_blocks(rm)
                    repo_name = ru.rsplit("/", 1)[-1]
                    bv, by, _, bdoi = extract_venue_year_from_bibtex(bibs, repo_name, title)
                    if bv and by in (2025, 2026):
                        venue, pub_year, proof = bv, by, f"chG_readme_bib:{bv} {by}"
                        if bdoi and not doi:
                            doi = bdoi
                        break
                    rv, ry, ev = extract_venue_year_from_readme_text(rm[:4500], repo_name=repo_name)
                    if rv and ry in (2025, 2026):
                        venue, pub_year, proof = rv, ry, f"chG_readme_hdr:{ev}"
                        break

        if not venue or pub_year not in (2025, 2026):
            return

        stats.inc("chG_venue_matched")
        verify_candidate_record(
            {
                "title": title,
                "venue": venue,
                "pub_year": pub_year,
                "doi": doi,
                "pdf_url": r["pdf_url"],
                "hint_repos": hint_repos,
                "abstract": abstract,
                "subchannel": "chG_datacite",
                "venue_proof": proof,
            },
            stats, dedup_lock, local_seen_repos, local_seen_titles, inflight_titles, dry_run=dry_run,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(resolve_and_verify_dc, r) for r in rppg_dc]
        for f in concurrent.futures.as_completed(futs):
            try:
                f.result()
            except Exception as exc:
                stats.inc("chG_exceptions")
                log(f"[Channel G] worker exception: {exc}")

    log(f"=== [Channel G] Complete | venue_matched={stats.c['chG_venue_matched']} verified_total={stats.c['verified_seeds']} ===")


# ---------------------------------------------------------------------------
# 12c. CHANNEL H — Curated rPPG Paper-List Extraction -> Strict Independent Verification
# ---------------------------------------------------------------------------
def run_channel_h_awesome_index(
    stats: Stats,
    dedup_lock: threading.Lock,
    local_seen_repos: set[str],
    local_seen_titles: set[str],
    inflight_titles: set[str],
    arxiv_title_cache: dict[str, dict[str, Any] | None],
    arxiv_cache_lock: threading.Lock,
    workers: int,
    dry_run: bool,
) -> None:
    """Use updated public rPPG paper list (seven0813/Awesome-rPPG) purely as discovery pointers;
    every single candidate is INDEPENDENTLY verified via arxiv.org/abs HTML, Crossref, own repo README,
    and core.verify_and_store_seed (strict 2025/2026 + core.VENUE_TIERS + downloadable PDF + two-way repo).
    """
    log("=== [Channel H] Curated rPPG Index Pointer Sweep (independent strict verification) ===")
    raw_bytes = http_get_bytes("https://raw.githubusercontent.com/seven0813/Awesome-rPPG/master/README.md", timeout=20, retries=2)
    if not raw_bytes:
        log("[Channel H] Failed to fetch Awesome-rPPG index")
        return
    raw = raw_bytes.decode("utf-8", errors="ignore")

    rows_to_check: list[dict[str, Any]] = []
    for ln in raw.splitlines():
        s = ln.strip()
        if not s.startswith("|") or ("2025" not in s and "2026" not in s):
            continue
        cols = [c.strip() for c in s.strip("|").split("|")]
        if len(cols) < 3:
            continue
        paper_col, venue_col, code_col = cols[0], cols[1], cols[2]
        tm = re.search(r"\[\*\*(.+?)\*\*\]\((https?://[^)]+)\)", paper_col)
        if not tm:
            continue
        title = html.unescape(tm.group(1)).strip()
        paper_link = tm.group(2).strip()
        if not is_rppg_paper(title, ""):
            continue
        gh_urls = extract_repo_urls(code_col, paper_link)
        aid = ""
        am = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5})", paper_link)
        if am:
            aid = am.group(1)
        rows_to_check.append({
            "title": title, "paper_link": paper_link, "venue_col": venue_col,
            "arxiv_id": aid, "gh_urls": gh_urls,
        })

    log(f"[Channel H] Parsed {len(rows_to_check)} 2025-2026 rPPG rows from curated index")

    def verify_row(row: dict[str, Any]) -> None:
        title = row["title"]
        nt = core.norm_title(title)
        with dedup_lock:
            if nt in local_seen_titles:
                return
        # Reject workshops/non-target venues explicitly stated in table
        if BAD_TRACK_RE.search(row["venue_col"]) or FALSE_VENUE_CTX_RE.search(row["venue_col"]):
            return

        venue = ""
        pub_year = 0
        proof = ""
        doi = ""
        abstract = ""
        pdf_cands: list[str] = []
        hint_repos = list(row["gh_urls"])

        # 1. If arXiv ID present, inspect arxiv.org/abs/<id> HTML
        if row["arxiv_id"]:
            ax = fetch_arxiv_abs_meta(row["arxiv_id"])
            if ax.get("title"):
                title = ax["title"]
            abstract = ax.get("abstract", "")
            doi = ax.get("doi", "")
            pdf_cands.append(f"https://arxiv.org/pdf/{row['arxiv_id']}.pdf")
            for u in extract_repo_urls(abstract, ax.get("comment", "")):
                if u not in hint_repos:
                    hint_repos.append(u)
            av, ay, ap, hrej = parse_arxiv_venue_and_year(
                ax.get("comment", ""), ax.get("journal_ref", ""),
                ax.get("date", ""), ax.get("date", ""), doi=doi
            )
            if hrej:
                return
            if av and ay in (2025, 2026):
                venue, pub_year, proof = av, ay, f"chH_{ap}"

        # 2. Check Crossref by DOI or title (authoritative!)
        if not venue:
            cv, cy, cdoi, cproof, cr_bad = crossref_verify_by_title(title)
            if cr_bad:
                return
            if cv and cy in (2025, 2026):
                venue, pub_year, proof = cv, cy, f"chH_{cproof}"
                if cdoi and not doi:
                    doi = cdoi

        # 3. Check official repo README (for venue proof + extra arXiv/PDF links!)
        for ru in hint_repos[:2]:
            rm = fetch_raw_readme_from_repo_url(ru)
            if not rm or JUNK_README_HEAD_RE.search(rm[:1200]):
                continue
            if BAD_TRACK_RE.search(rm[:700]):
                return
            rids = extract_readme_identifiers(rm, "", "")
            for aid in rids["arxiv_ids"]:
                pdf_cands.append(f"https://arxiv.org/pdf/{aid}.pdf")
            pdf_cands.extend(rids["pdf_urls"])
            if not venue:
                bibs = extract_bibtex_blocks(rm)
                rname = ru.rsplit("/", 1)[-1]
                bv, by, _, bdoi = extract_venue_year_from_bibtex(bibs, rname, title)
                if bv and by in (2025, 2026):
                    venue, pub_year, proof = bv, by, f"chH_readme_bib:{bv} {by}"
                    if bdoi and not doi:
                        doi = bdoi
                else:
                    rv, ry, ev = extract_venue_year_from_readme_text(rm[:4500], repo_name=rname)
                    if rv and ry in (2025, 2026):
                        venue, pub_year, proof = rv, ry, f"chH_readme_hdr:{ev}"

        if not venue or pub_year not in (2025, 2026) or venue not in core.VENUE_TIERS:
            return

        if doi and not any("arxiv.org/pdf/" in u for u in pdf_cands):
            pdf_cands.extend(unpaywall_pdf_urls(doi))
        pdf_url = pick_working_pdf_url(pdf_cands)
        if not pdf_url:
            ax = arxiv_lookup_by_title(title, arxiv_title_cache, arxiv_cache_lock)
            if ax:
                pdf_url = ax["pdf_url"]
        if not pdf_url:
            return

        verify_candidate_record(
            {
                "title": title,
                "venue": venue,
                "pub_year": pub_year,
                "doi": doi,
                "pdf_url": pdf_url,
                "hint_repos": hint_repos,
                "abstract": abstract,
                "subchannel": "chH_awesome_verified",
                "venue_proof": proof,
            },
            stats, dedup_lock, local_seen_repos, local_seen_titles, inflight_titles, dry_run=dry_run,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(verify_row, row) for row in rows_to_check]
        for f in concurrent.futures.as_completed(futs):
            try:
                f.result()
            except Exception as exc:
                log(f"[Channel H] exception: {exc}")

    log(f"=== [Channel H] Complete | verified_total={stats.c['verified_seeds']} ===")


# ---------------------------------------------------------------------------
# 13. Main Entry Point
# ---------------------------------------------------------------------------
def collect_all_rppg_seeds_in_pool() -> list[dict[str, Any]]:
    """Scan shared VERIFIED_SEEDS.jsonl to inventory all 2025-2026 rPPG seeds (from us + siblings)."""
    out: list[dict[str, Any]] = []
    if not core.VERIFIED_JSONL.exists():
        return out
    for ln in core.VERIFIED_JSONL.read_text(errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
        except Exception:
            continue
        if r.get("source_channel") == SOURCE_CHANNEL or is_rppg_paper(r.get("title", ""), r.get("abstract_snippet", "")):
            out.append({
                "slug": r["slug"],
                "title": r["title"],
                "venue": r["venue"],
                "venue_tier": r.get("venue_tier", ""),
                "pub_year": r["pub_year"],
                "doi": r.get("doi", ""),
                "paper_url": r.get("paper_url", ""),
                "repo_url": r["repo_url"],
                "pdf_pages": r["pdf_pages"],
                "n_code_files": r.get("n_code_files", 0),
                "source_channel": r.get("source_channel", ""),
                "hint_theme": r.get("hint_theme", ""),
                "verify_reason": r.get("verify_reason", ""),
            })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Subagent 5: Dedicated rPPG 2025-2026 Harvester")
    ap.add_argument("--channels", default="G,C,D,B,E", help="Comma-separated channels (G=DataCite, C=EuropePMC, D=Crossref, B=GitHub+Labs, E=Rescue, A=arXivAPI)")
    ap.add_argument("--workers", type=int, default=6, help="Verification worker threads")
    ap.add_argument("--dry-run", action="store_true", help="Discover and verify venue/PDF without storing seeds")
    args = ap.parse_args()

    core.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if CANDIDATES_DUMP.exists() and not args.dry_run:
        CANDIDATES_DUMP.unlink()

    t0 = time.time()
    stats = Stats()
    dedup_lock = threading.Lock()
    local_seen_repos, local_seen_titles, _ = core.load_dedup_state()
    inflight_titles: set[str] = set()
    arxiv_title_cache: dict[str, dict[str, Any] | None] = {}
    arxiv_cache_lock = threading.Lock()

    chans = [c.strip().upper() for c in args.channels.split(",") if c.strip()]
    log(
        f"=== Starting Subagent 5 (rPPG 2025-2026 Dedicated Harvester) | "
        f"channels={chans} workers={args.workers} existing_pool={len(local_seen_titles)} dry_run={args.dry_run} ==="
    )

    if "A" in chans:
        run_channel_a_arxiv(stats, dedup_lock, local_seen_repos, local_seen_titles, inflight_titles, args.workers, args.dry_run)
    if "G" in chans:
        run_channel_g_datacite(stats, dedup_lock, local_seen_repos, local_seen_titles, inflight_titles, args.workers, args.dry_run)
    if "H" in chans:
        run_channel_h_awesome_index(stats, dedup_lock, local_seen_repos, local_seen_titles, inflight_titles, arxiv_title_cache, arxiv_cache_lock, args.workers, args.dry_run)
    if "C" in chans:
        run_channel_c_epmc(stats, dedup_lock, local_seen_repos, local_seen_titles, inflight_titles, arxiv_title_cache, arxiv_cache_lock, args.workers, args.dry_run)
    if "D" in chans:
        run_channel_d_crossref(stats, dedup_lock, local_seen_repos, local_seen_titles, inflight_titles, arxiv_title_cache, arxiv_cache_lock, args.workers, args.dry_run)
    if "B" in chans:
        # Refresh dedup state before GitHub sweep
        r_disk, t_disk, _ = core.load_dedup_state()
        with dedup_lock:
            local_seen_repos.update(r_disk)
            local_seen_titles.update(t_disk)
        run_channel_b_github(stats, dedup_lock, local_seen_repos, local_seen_titles, inflight_titles, arxiv_title_cache, arxiv_cache_lock, args.workers, args.dry_run)
    if "E" in chans and not args.dry_run:
        run_rescue_missing_repo(stats, dedup_lock, local_seen_repos, local_seen_titles, inflight_titles, dry_run=args.dry_run)

    elapsed = round(time.time() - t0, 1)
    all_rppg_in_pool = collect_all_rppg_seeds_in_pool()
    rppg_dedicated_in_pool = [r for r in all_rppg_in_pool if r.get("source_channel") == SOURCE_CHANNEL]
    by_venue_all = Counter(r["venue"] for r in all_rppg_in_pool)
    by_year_all = Counter(str(r["pub_year"]) for r in all_rppg_in_pool)

    summary = {
        "worker": SOURCE_CHANNEL,
        "finished_utc": core.utc_now(),
        "elapsed_sec": elapsed,
        "dry_run": args.dry_run,
        "channels_run": chans,
        "newly_verified_this_run": stats.c["verified_seeds"],
        "total_rppg_dedicated_in_pool": len(rppg_dedicated_in_pool),
        "total_rppg_seeds_in_shared_pool": len(all_rppg_in_pool),
        "by_venue_all_rppg": dict(by_venue_all.most_common()),
        "by_year_all_rppg": dict(by_year_all),
        "by_venue_new_this_run": dict(stats.by_venue.most_common()),
        "by_year_new_this_run": dict(stats.by_year),
        "by_subchannel_new_this_run": dict(stats.by_channel),
        "counters": dict(stats.c),
        "seeds_added_this_run": stats.seeds,
        "all_rppg_dedicated_in_pool": rppg_dedicated_in_pool,
        "all_rppg_seeds_in_pool": all_rppg_in_pool,
    }
    if not args.dry_run:
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log(
        f"=== FINISHED Subagent 5 in {elapsed}s | new_this_run={stats.c['verified_seeds']} "
        f"| total_rppg_dedicated={len(rppg_dedicated_in_pool)} "
        f"| total_rppg_in_pool={len(all_rppg_in_pool)} | by_venue_all={dict(by_venue_all)} "
        f"| by_year_all={dict(by_year_all)} ==="
    )


if __name__ == "__main__":
    main()
