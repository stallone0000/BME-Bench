#!/usr/bin/env python3
"""Subagent 2: arXiv 2025-2026 Top-Venue BME Full-Text PDF + Official Repo Harvester.

Queries export.arxiv.org/api/query across all 10 IEEE EMBC 2025 themes and all
Tier 1 / Tier 2 / Tier 3 venues in bme_harvest_core.VENUE_TIERS with strict:
  - >= 3.25s spacing between every export.arxiv.org API request (zero 429s)
  - 100% strict 2025-2026 publication year enforcement
  - Strict acceptance/publication proof in arxiv:comment or arxiv:journal_ref
  - Strict rejection of workshops, challenges, posters, demos, short papers,
    extended abstracts, doctoral consortiums, preprints/under-review/submitted-to
  - Priority verification: candidates mentioning github.com/gitlab.com in
    abstract/comment first, followed by all remaining matched top-venue papers
  - 16-thread parallel verification via bme_harvest_core.verify_and_store_seed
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

NS = {
    "a": "http://www.w3.org/2005/Atom",
    "os": "http://a9.com/-/spec/opensearch/1.1/",
    "ax": "http://arxiv.org/schemas/atom",
}

LOG_PATH = core.LOGS_DIR / "worker_arxiv_bme_2025_2026.log"
CANDS_PATH = core.LOGS_DIR / "worker_arxiv_candidates.jsonl"
SUMMARY_PATH = core.LOGS_DIR / "worker_arxiv_summary.json"
SOURCE_CHANNEL = "arxiv_api_2025_2026"

ARXIV_API_MIN_INTERVAL = 3.25
_ARXIV_LOCK = threading.Lock()
_LAST_ARXIV_TS = 0.0

_PDF_START_LOCK = threading.Lock()
_LAST_PDF_START_TS = 0.0
PDF_START_MIN_INTERVAL = 0.30

_DEDUP_LOCK = threading.Lock()
_LAST_DEDUP_REFRESH_TS = 0.0

_LOG_LOCK = threading.Lock()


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


# ---------------------------------------------------------------------------
# Venue registry: (canonical_name, is_conference, compiled_regex)
# Order matters! Specific multi-word venues MUST precede broad names like
# Nature, Science, Cell, Optica, Bioinformatics.
# ---------------------------------------------------------------------------
VENUE_SPECS: list[tuple[str, bool, re.Pattern[str]]] = [
    # Tier 1 CNS Specific Flagships (Journals)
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
    # Tier 2 BME Specific Journals & Conferences
    ("IEEE TMI", False, re.compile(r"\b(?:IEEE\s+Transactions\s+on\s+Medical\s+Imaging|Transactions\s+on\s+Medical\s+Imaging|IEEE\s+Trans\.?\s*(?:on\s+)?Med\.?\s*Imag(?:ing)?\.?|IEEE\s+TMI)\b", re.I)),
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
    ("IEEE TBME", False, re.compile(r"\b(?:IEEE\s+Transactions\s+on\s+Biomedical\s+Engineering|Transactions\s+on\s+Biomedical\s+Engineering|IEEE\s+Trans\.?\s*(?:on\s+)?Biomed\.?\s*Eng\.?|(?:IEEE\s+)?TBME)\b", re.I)),
    ("IEEE TNSRE", False, re.compile(r"\b(?:IEEE\s+Transactions\s+on\s+Neural\s+Systems\s+and\s+Rehabilitation\s+Engineering|Neural\s+Systems\s+and\s+Rehabilitation\s+Engineering|IEEE\s+Trans\.?\s*(?:on\s+)?Neural\s*Syst\.?\s*Rehabil\.?\s*Eng\.?|(?:IEEE\s+)?TNSRE)\b", re.I)),
    ("IEEE JBHI", False, re.compile(r"\b(?:IEEE\s+Journal\s+of\s+Biomedical\s+and\s+Health\s+Informatics|Journal\s+of\s+Biomedical\s+and\s+Health\s+Informatics|IEEE\s+J\.?\s*(?:of\s+)?Biomed\.?\s*Health\s*Inform\.?|(?:IEEE\s+)?JBHI)\b", re.I)),
    ("Journal of Neural Engineering", False, re.compile(r"\b(?:Journal\s+of\s+Neural\s+Engineering|J\.?\s*Neural\s*Eng\.?)\b", re.I)),
    ("JAMIA", False, re.compile(r"\b(?:JAMIA(?!\s+Open)|Journal\s+of\s+the\s+American\s+Medical\s+Informatics\s+Association)\b", re.I)),
    ("npj Digital Medicine", False, re.compile(r"\bnpj\s+Digital\s+Medicine\b", re.I)),
    ("CMAME", False, re.compile(r"\b(?:CMAME|Computer\s+Methods\s+in\s+Applied\s+Mechanics\s+and\s+Engineering|Comput\.?\s*Methods\s*Appl\.?\s*Mech\.?\s*Eng\.?)\b", re.I)),
    ("Biomechanics and Modeling in Mechanobiology", False, re.compile(r"\bBiomechanics\s+and\s+Modeling\s+in\s+Mechanobiology\b", re.I)),
    ("Journal of Biomechanics", False, re.compile(r"\b(?:Journal\s+of\s+Biomechanics|J\.?\s*Biomech\.?)\b", re.I)),
    ("Physics in Medicine & Biology", False, re.compile(r"\b(?:Physics\s+in\s+Medicine\s*(?:&|and)\s*Biology|Phys\.?\s*Med\.?\s*Biol\.?)\b", re.I)),
    ("Medical Physics", False, re.compile(r"(?<!Clinical )(?<!Applied )\b(?:Medical\s+Physics|Med\.?\s*Phys\.?)\b", re.I)),
    ("Annals of Biomedical Engineering", False, re.compile(r"\b(?:Annals\s+of\s+Biomedical\s+Engineering|Ann\.?\s*Biomed\.?\s*Eng\.?)\b", re.I)),
    ("IEEE TMRB", False, re.compile(r"\b(?:IEEE\s+Transactions\s+on\s+Medical\s+Robotics\s+and\s+Bionics|Transactions\s+on\s+Medical\s+Robotics\s+and\s+Bionics|(?:IEEE\s+)?TMRB)\b", re.I)),
    ("IEEE T-RO", False, re.compile(r"\b(?:IEEE\s+Transactions\s+on\s+Robotics|IEEE\s+Trans\.?\s*(?:on\s+)?Robot\.?|IEEE\s+T-?RO)\b", re.I)),
    ("IJRR", False, re.compile(r"\b(?:IJRR|International\s+Journal\s+of\s+Robotics\s+Research)\b", re.I)),
    ("RSS", True, re.compile(r"\b(?:Robotics:\s*Science\s+and\s+Systems|RSS\s*(?:202[56]|['’]2[56]))\b", re.I)),
    ("ICRA", True, re.compile(r"\b(?:ICRA|International\s+Conference\s+on\s+Robotics\s+and\s+Automation)\b", re.I)),
    ("IROS", True, re.compile(r"\b(?:IROS|International\s+Conference\s+on\s+Intelligent\s+Robots\s+and\s+Systems)\b", re.I)),
    ("CoRL", True, re.compile(r"\b(?:CoRL|Conference\s+on\s+Robot\s+Learning)\b", re.I)),
    ("IEEE/ACM TCBB", False, re.compile(r"\b(?:(?:IEEE/ACM\s+)?Transactions\s+on\s+Computational\s+Biology\s+and\s+Bioinformatics|(?:IEEE/ACM\s+)?Trans\.?\s*(?:on\s+)?Comput\.?\s*Biol\.?\s*Bioinform\.?|(?:IEEE/ACM\s+)?TCBB)\b", re.I)),
    ("ISMB", True, re.compile(r"\b(?:ISMB(?:/ECCB)?|Intelligent\s+Systems\s+for\s+Molecular\s+Biology)\b", re.I)),
    ("RECOMB", True, re.compile(r"\b(?:RECOMB|Research\s+in\s+Computational\s+Molecular\s+Biology)\b", re.I)),
    ("Genome Research", False, re.compile(r"\bGenome\s+Research\b", re.I)),
    ("Nucleic Acids Research", False, re.compile(r"\bNucleic\s+Acids\s+Research\b", re.I)),
    ("Bioinformatics", False, re.compile(
        r"(?<!BMC )(?<!Briefings in )(?<!Frontiers in )(?<!Journal of )(?<!Conference on )"
        r"(?<!Symposium on )(?<!Workshop on )(?<!and )(?<!Transactions on )(?<!Applied )"
        r"(?<!Current )(?<!Trends in )(?<!Methods in )(?<!International )"
        r"\b(?:Oxford\s+)?Bioinformatics\b"
        r"(?!\s+(?:Advances|and|in|for|Conference|Workshop|Symposium|Congress|Biomedicine|Medicine|Letters|Reports|Open))",
        re.I,
    )),
    # Tier 3 CCF-A / THU-A
    ("NeurIPS", True, re.compile(r"\b(?:NeurIPS|Neural\s+Information\s+Processing\s+Systems)\b", re.I)),
    ("ICML", True, re.compile(r"\b(?:ICML|International\s+Conference\s+on\s+Machine\s+Learning)\b", re.I)),
    ("ICLR", True, re.compile(r"\b(?:ICLR|International\s+Conference\s+on\s+Learning\s+Representations)\b", re.I)),
    ("CVPR", True, re.compile(r"\b(?:CVPR|Computer\s+Vision\s+and\s+Pattern\s+Recognition)\b", re.I)),
    ("ICCV", True, re.compile(r"\b(?:ICCV|International\s+Conference\s+on\s+Computer\s+Vision)\b", re.I)),
    ("SIGGRAPH", True, re.compile(r"\bSIGGRAPH\b", re.I)),
    ("MobiCom", True, re.compile(r"\bMobiCom\b", re.I)),
    ("MobiSys", True, re.compile(r"\bMobiSys\b", re.I)),
    ("SenSys", True, re.compile(r"\bSenSys\b", re.I)),
    ("UbiComp/IMWUT", False, re.compile(r"\b(?:IMWUT|UbiComp|Interactive,\s*Mobile,\s*Wearable\s+and\s+Ubiquitous\s+Technologies|Interact\.?\s*Mob\.?\s*Wearable\s*Ubiquitous\s*Technol\.?)\b", re.I)),
    ("SC", True, re.compile(r"\b(?:SC['’]?2[56]|Supercomputing\s+202[56])\b", re.I)),
    ("ASPLOS", True, re.compile(r"\bASPLOS\b", re.I)),
    ("PPoPP", True, re.compile(r"\bPPoPP\b", re.I)),
    ("OSDI", True, re.compile(r"\bOSDI\b", re.I)),
    ("SOSP", True, re.compile(r"\bSOSP\b", re.I)),
    # Broad Tier 1 CNS (must be LAST and ultra-strict!)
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

# Verify every VENUE_SPECS canonical name exists in core.VENUE_TIERS
for _vname, _, _ in VENUE_SPECS:
    assert _vname in core.VENUE_TIERS, f"Venue {_vname!r} missing from core.VENUE_TIERS"

# Hard rejection of non-main-track venues (workshops, challenges, posters, demos, short papers, doctoral consortium)
BAD_TRACK_RE = re.compile(
    r"\b("
    r"workshop|workshops|ws\b|challenge|challenges|grand\s+challenge|competition|shared\s+task|"
    r"poster|posters|demo|demos|demonstration|short\s+paper|extended\s+abstract|abstract\s+only|"
    r"abstract\s+track|late[- ]breaking|work[- ]in[- ]progress|wip\b|doctoral\s+consortium|"
    r"doctoral\s+symposium|student\s+abstract|position\s+paper|blue\s+sky|tiny\s+paper|"
    r"findings\s+of|companion\s+proceedings|adjunct\s+proceedings|satellite\s+event|satellite|"
    r"tutorial|matters\s+arising|correspondence|erratum|corrigendum|retraction|comment\s+on|"
    r"reply\s+to|response\s+to|held\s+in\s+conjunction\s+with|in\s+conjunction\s+with|"
    r"co-?located\s+with|benchmark\s+challenge|special\s+session|"
    # Unambiguous MICCAI/CVPR/ICRA/NeurIPS workshop & challenge acronyms
    r"FLARE|FLARE25|FLARE26|BraTS|BraTS-[A-Za-z0-9]+|CHIMERA|SASHIMI|MLMI|ASMUS|UNSURE|"
    r"GRAIL|FAIMI|STACOM|OMIA|MLCN|DeCaF|CaPTion|DGM4MICCAI|AE-?CAI|EPIMI|ELAMI|MILLanD|"
    r"RAMBO|REMIA|MedAGI|RAMI|RASEI|CVAMD|ML4H|TS4H|GenBio|Learn2Reg|ISLES|SWITCH\+|"
    r"AutoPET|ToothFairy|AortaSeg|PANTHER|HNTS-?MRG|MBAS|TopCoW|HECKTOR|SegRap|"
    r"CMRxRecon|CMRxMotion|PENGWIN|SurgToolLoc|EndoVis|PhaKIR|HepaSeg|CURIOUS|"
    r"Deep-?Breath|DEMI|L3D-?IVU|AIM-?FM|MedVQA|MMIA|BioNLP|ClinicalNLP|LMRL|"
    r"GenAI4Health|MedNeurIPS|FM4Science|AI4Mat|AI4Science|BioML|MLSB|LM4Health|CARE202[56]"
    r")\b"
    r"|[A-Za-z0-9_.\-]+@(?:MICCAI|CVPR|ICCV|NeurIPS|ICML|ICLR|ICRA|IROS|ISBI|MIDL|RSS|CoRL|MobiCom|MobiSys|SenSys|UbiComp|SIGGRAPH|ISMB|RECOMB)\b"
    r"|\b(?:Springer\s+Nature|Proceedings\s+of\s+Machine\s+Learning\s+Research|PMLR)\b(?=.*MICCAI)"
    r"|\bMICCAI\s+(?:Workshop|Challenge|Satellite|FLARE|BraTS|CLIP|PRIME|MOVI|DART|TIA|MELA|FOMO)\b",
    re.I,
)

# Negative acceptance status (not yet accepted, rejected, withdrawn, preprint, extended-version submission)
NEG_STATUS_RE = re.compile(
    r"\b("
    r"submitted|sumbmitted|sumitted|submited|submitting|submission|"
    r"under\s+review|in\s+review|under\s+revision|minor\s+revision|major\s+revision|"
    r"revised\s+and\s+resubmitted|under\s+consideration|under\s+peer\s+review|"
    r"rejected|withdrawn|retracted|to\s+be\s+submitted|will\s+be\s+submitted|"
    r"in\s+preparation|preparing\s+for|intended\s+for|for\s+review|review\s+version|"
    r"manuscript\s+submitted|sent\s+to|currently\s+under|awaiting\s+decision|"
    r"not\s+accepted|extended\s+version\s+of|working\s+paper|draft"
    r")\b",
    re.I,
)

# Explicit positive acceptance/publication cues
POS_STATUS_RE = re.compile(
    r"\b("
    r"accepted|accept\s+(?:at|to|in|by|for)|published|to\s+appear|appearing\s+in|will\s+appear|"
    r"in\s+press|forthcoming|camera[- ]ready|final\s+version|early\s+accept|"
    r"oral\s+presentation|oral\s+paper|\boral\b|spotlight|highlight|best\s+paper|"
    r"proceedings\s+of|presented\s+at|version\s+of\s+record|published\s+online|"
    r"early\s+access|vol\.?\s*\d+|article\s+\d+"
    r")\b",
    re.I,
)

# Match standalone years 2000-2029 or apostrophe-years like '25 / '26
YEAR_4_RE = re.compile(r"\b(20[0-2]\d)\b")
YEAR_SHORT_RE = re.compile(r"(?:MICCAI|IPMI|MIDL|ISBI|NeurIPS|ICML|ICLR|CVPR|ICCV|ICRA|IROS|RSS|CoRL|MobiCom|MobiSys|SenSys|UbiComp|IMWUT|SIGGRAPH|ISMB|RECOMB|SC)['’]?(2[0-9])\b", re.I)

# Reject false journal-name prefixes before Bioinformatics or Medical Physics
FALSE_VENUE_CTX_RE = re.compile(
    r"\b(Conference\s+on\s+Bioinformatics|Bioinformatics\s+and\s+Biomedicine|BIBM|"
    r"BMC\s+Bioinformatics|Briefings\s+in\s+Bioinformatics|Frontiers\s+in\s+Bioinformatics|"
    r"Applied\s+Clinical\s+Medical\s+Physics|JACMP|JAMIA\s+Open|PNAS\s+Nexus|"
    r"Nature\s+Communications\s+Earth|Communications\s+Medicine|Communications\s+Biology|"
    r"Scientific\s+Reports|IEEE\s+Access|IEEE\s+RA-?L|Robotics\s+and\s+Automation\s+Letters|"
    r"Sensors|PLOS\s+ONE|Frontiers\s+in|MDPI|ICONIP|AIME\s+202[56])\b",
    re.I,
)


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
    m = re.search(r"[./](202[56])[./]", doi)
    return int(m.group(1)) if m else None


def _match_venue_in_clause(clause: str) -> tuple[str, bool, re.Match[str]] | None:
    for vname, is_conf, pat in VENUE_SPECS:
        m = pat.search(clause)
        if m:
            # Extra check against false journal contexts in the same clause
            if vname in ("Bioinformatics", "Medical Physics", "JAMIA", "PNAS", "Nature Communications", "Nature", "Science", "Cell", "IEEE T-RO"):
                if FALSE_VENUE_CTX_RE.search(clause):
                    # Only skip if the false venue string actually overlaps or dominates the match
                    bad_m = FALSE_VENUE_CTX_RE.search(clause)
                    if bad_m and (bad_m.start() <= m.end() and m.start() <= bad_m.end()):
                        continue
            return vname, is_conf, m
    return None


def parse_venue_and_year(
    comment: str,
    journal_ref: str,
    published: str,
    updated: str,
    doi: str = "",
) -> tuple[str, int, str] | None:
    """Strictly validate acceptance/publication in 2025 or 2026 at a core.VENUE_TIERS venue.

    Returns (canonical_venue, pub_year, proof_source) or None.
    """
    co = " ".join((comment or "").split())
    jr = " ".join((journal_ref or "").split())
    pub_y = int(published[:4]) if published and len(published) >= 4 and published[:4].isdigit() else 0
    upd_y = int(updated[:4]) if updated and len(updated) >= 4 and updated[:4].isdigit() else 0

    # --- 1. Authoritative journal_ref check ---
    if jr and not BAD_TRACK_RE.search(jr) and not NEG_STATUS_RE.search(jr):
        mv = _match_venue_in_clause(jr)
        if mv:
            vname, is_conf, _ = mv
            # If conference in journal_ref, make sure comment doesn't reveal it's a workshop/challenge/poster/short paper
            if is_conf and BAD_TRACK_RE.search(co):
                return None
            # Reject if journal_ref explicitly cites Springer Nature for a non-Nature venue
            jr_years = extract_years_from_text(jr)
            valid_ys = [y for y in jr_years if y in (2025, 2026)]
            bad_ys = [y for y in jr_years if y not in (2025, 2026)]
            if valid_ys and not bad_ys:
                return vname, max(valid_ys), f"jr:{jr[:100]}"
            if valid_ys and bad_ys:
                # e.g. conference edition vs copyright — reject if 2024 or 2027 present
                if any(y in (2024, 2027) for y in bad_ys):
                    return None
                return vname, max(valid_ys), f"jr:{jr[:100]}"
            if not jr_years and not is_conf:
                # Journal ref without year: check comment/DOI or strictly 2025/2026 submission
                co_years = extract_years_from_text(co)
                if any(y not in (2025, 2026) for y in co_years):
                    return None
                if co_years:
                    return vname, max(co_years), f"jr+co_yr:{jr[:80]}"
                dy = extract_doi_year(doi)
                if dy in (2025, 2026):
                    return vname, dy, f"jr+doi_yr:{jr[:80]}"
                if pub_y in (2025, 2026) and upd_y in (2025, 2026):
                    return vname, upd_y, f"jr+arxiv_2526:{jr[:80]}"

    # --- 2. Comment clause-by-clause check ---
    if not co:
        return None

    # Split into sentence-like clauses (avoid splitting inside URLs or abbreviations like Trans. Med.)
    co_no_urls = re.sub(r"https?://\S+", " ", co)
    clauses = [c.strip() for c in re.split(r"(?:\.(?:\s+|$)|[;\n]+)", co_no_urls) if c.strip()]
    whole_has_neg = bool(NEG_STATUS_RE.search(co_no_urls))
    whole_has_preprint = bool(re.search(r"\bpreprint\b", co_no_urls, re.I))

    for clause in clauses:
        if BAD_TRACK_RE.search(clause):
            continue
        if NEG_STATUS_RE.search(clause):
            continue
        mv = _match_venue_in_clause(clause)
        if not mv:
            continue
        vname, is_conf, m = mv

        # If conference, reject if ANYWHERE in comment mentions workshop/challenge/poster/demo/short paper
        if is_conf and BAD_TRACK_RE.search(co_no_urls):
            continue

        # Check positive acceptance proof
        has_pos = bool(POS_STATUS_RE.search(clause))
        if not has_pos:
            # Allow concise venue+year declaration ONLY for conferences/IMWUT when ENTIRE comment has zero negative/preprint markers
            # e.g., "MICCAI 2026", "10 pages, 4 figures, ICLR 2025", "ICRA 2026"
            if whole_has_neg or whole_has_preprint:
                continue
            if not is_conf and vname != "UbiComp/IMWUT":
                continue
            # Must explicitly have 2025 or 2026 right next to the conference name in this clause
            if not re.search(r"(?:202[56]|['’]2[56])\b", clause):
                continue
            # Must not contain vague status verbs like "for", "toward", "review"
            if re.search(r"\b(review|submit|submission|target|draft|preprint|workshop|challenge|poster|demo|short|abstract|extended)\b", co_no_urls, re.I):
                continue

        # Year validation
        cl_years = extract_years_from_text(clause)
        if not cl_years:
            # Look at full comment years ONLY if single consistent 2025/2026
            all_co_years = extract_years_from_text(co_no_urls)
            if any(y not in (2025, 2026) for y in all_co_years):
                continue
            cl_years = all_co_years

        bad_ys = [y for y in cl_years if y not in (2025, 2026)]
        valid_ys = [y for y in cl_years if y in (2025, 2026)]
        if bad_ys:
            # Reject 2024, 2027, or any non-2025/2026 venue year
            continue

        if valid_ys:
            return vname, max(valid_ys), f"co:{clause[:100]}"

        # No year in comment: ONLY allowed for JOURNALS with explicit POS_STATUS_RE and provably 2025/2026 arXiv origin
        if not is_conf and has_pos:
            dy = extract_doi_year(doi)
            if dy in (2025, 2026):
                return vname, dy, f"co+doi_yr:{clause[:90]}"
            if pub_y in (2025, 2026) and upd_y in (2025, 2026):
                return vname, upd_y, f"co+arxiv_2526:{clause[:90]}"

    return None


# ---------------------------------------------------------------------------
# Repo URL extraction from arXiv summary + comment
# ---------------------------------------------------------------------------
REPO_URL_RE = re.compile(
    r"(?:https?://(?:www\.)?)?(github\.com|gitlab\.com)/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)",
    re.I,
)


def extract_hint_repos(*texts: str) -> list[str]:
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
            seen.add(nr)
            out.append(nr)
    return out


# ---------------------------------------------------------------------------
# Lightweight theme hint for downstream gpt-6-luna classifier & dashboarding
# ---------------------------------------------------------------------------
THEME_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("T06_CPS", re.compile(r"\b(hemodynamic|cardiovascular|blood flow|arterial|coronary|aortic|ffr\b|myocardi|arrhythmi|electrophysiolog|respiratory mechanics|ventilator|pulmonary flow|cardiac cfd)\b", re.I)),
    ("T10_TDST", re.compile(r"\b(radiotherap|dosimetr|imrt\b|vmat\b|brachytherap|proton therapy|hifu\b|ablation|artificial pancreas|insulin|glycemic|anesthesia|vasopressor|drug delivery|pharmacokinet|dose prediction|dose optimization)\b", re.I)),
    ("T09_BRB", re.compile(r"\b(surgical robot|continuum robot|tendon-driven|concentric tube|needle steering|laparoscop|endoscop|catheter|da vinci|dvrk|exoskeleton|prosthe|orthotic|biomechanic|musculoskeletal|soft tissue|gait|rehabilitation robot)\b", re.I)),
    ("T07_NRE", re.compile(r"\b(brain-computer interface|\bbci\b|neuropixels|spike sort|neural decod|intracortical|ecog\b|seeg\b|deep brain stimulat|\bdbs\b|\btms\b|\btdcs\b|neuromodulat|neuroprosthe|neurorehab|cochlear|retinal implant)\b", re.I)),
    ("T08_BSWS", re.compile(r"\b(wearable|smartwatch|ubiquitous|contactless|radar.*vital|rf sensing|cuffless|blood pressure.*ppg|spo2|motion artifact.*wearable|edge.*vital|imu.*gait|smart ring|earable|haptic.*wearable)\b", re.I)),
    ("T02_BIIP_TECH", re.compile(r"\b(k-space|mri recon|ct recon|cone-beam|cbct|sparse-view|low-dose ct|metal artifact|beamforming|photoacoustic|optoacoustic|optical coherence tomography|\boct\b|super-resolution microscop|smlm|light-sheet|pet recon|spect recon|tomographic recon|inverse problem.*imaging|physics.*mri)\b", re.I)),
    ("T05_CSB", re.compile(r"\b(single-cell|scrna|spatial transcriptom|multi-omics|genomic|sequenc|nanopore|long-read|variant call|basecall|metagenom|proteom|protein design|rna design|antibody|molecular dynamics|bioinformatic|gene regulatory|phylogen|crispr)\b", re.I)),
    ("T01_BSP", re.compile(r"\b(electrocardiogra|\becg\b|\bekg\b|photoplethysmogra|\bppg\b|rppg|electroencephalogra|\beeg\b|meg\b|electromyogra|\bemg\b|semg\b|polysomnogra|\bpsg\b|sleep staging|physiological signal|biosignal)\b", re.I)),
    ("T11_BHI", re.compile(r"\b(electronic health record|\behr\b|\bicu\b|intensive care|sepsis|clinical decision|clinical trial|medical nlp|radiology report|clinical report|fhir|dicom|federated.*medical|digital twin.*clinical|triage|hospital|patient outcome)\b", re.I)),
    ("T03_MIC", re.compile(r"\b(segmentation|registration|histopatholog|whole-slide|\bwsi\b|pathology|tumor|lesion|organ|medical image|radiology|mri\b|ct\b|ultrasound|fundus|retinal|x-ray|mammogra|colonoscop|endoscop)\b", re.I)),
]


def infer_hint_theme(title: str, abstract: str, venue: str, query_hint: str = "") -> str:
    blob = f"{title} {abstract[:800]}"
    for code, pat in THEME_RULES:
        if pat.search(blob):
            return code
    if venue in ("Bioinformatics", "ISMB", "RECOMB", "Genome Research", "Cell Systems", "Nucleic Acids Research", "IEEE/ACM TCBB"):
        return "T05_CSB"
    if venue in ("MICCAI", "IPMI", "MIDL", "ISBI", "IEEE TMI", "Medical Image Analysis"):
        return "T03_MIC"
    if venue in ("Magnetic Resonance in Medicine", "Optica", "Light: Science & Applications", "Biomedical Optics Express"):
        return "T02_BIIP_TECH"
    if venue in ("IEEE TNSRE", "Journal of Neural Engineering"):
        return "T07_NRE"
    if venue in ("JAMIA", "npj Digital Medicine", "IEEE JBHI"):
        return "T11_BHI"
    if venue in ("MobiCom", "MobiSys", "SenSys", "UbiComp/IMWUT"):
        return "T08_BSWS"
    if venue in ("IEEE T-RO", "IJRR", "IEEE TMRB", "RSS", "ICRA", "IROS", "CoRL", "Science Robotics", "Journal of Biomechanics", "Biomechanics and Modeling in Mechanobiology"):
        return "T09_BRB"
    if venue in ("Medical Physics", "Physics in Medicine & Biology"):
        return "T10_TDST"
    return query_hint


# ---------------------------------------------------------------------------
# Comprehensive arXiv Query Matrix covering ALL 10 IEEE EMBC 2025 Themes
# Each item: (name, search_query, max_pages, page_size, query_hint_theme)
# ---------------------------------------------------------------------------
DATE_WIN = "submittedDate:[202301010000 TO 202612312359]"

QUERY_SPECS: list[tuple[str, str, int, int, str]] = [
    # --- Theme 2 & 3: Medical Imaging & Computing ---
    ("MICCAI_2526", "(co:MICCAI OR jr:MICCAI) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)", 5, 250, "T03_MIC"),
    ("IPMI_2526", '(co:IPMI OR jr:IPMI OR co:"Information Processing in Medical Imaging" OR jr:"Information Processing in Medical Imaging") AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 1, 200, "T03_MIC"),
    ("MIDL_2526", '(co:MIDL OR jr:MIDL OR co:"Medical Imaging with Deep Learning") AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 1, 250, "T03_MIC"),
    ("ISBI_2526", "(co:ISBI OR jr:ISBI) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)", 2, 250, "T03_MIC"),
    ("IEEE_TMI", f'(co:"Transactions on Medical Imaging" OR jr:"Transactions on Medical Imaging" OR co:"IEEE TMI" OR jr:"IEEE TMI" OR jr:"Trans. Med. Imaging") AND {DATE_WIN}', 2, 250, "T03_MIC"),
    ("MedIA", f'(co:"Medical Image Analysis" OR jr:"Medical Image Analysis" OR co:MedIA) AND {DATE_WIN}', 2, 250, "T03_MIC"),
    ("MRM", f'(co:"Magnetic Resonance in Medicine" OR jr:"Magnetic Resonance in Medicine" OR jr:"Magn. Reson. Med") AND {DATE_WIN}', 1, 200, "T02_BIIP_TECH"),
    ("MedPhys", f'(co:"Medical Physics" OR jr:"Medical Physics") AND {DATE_WIN}', 1, 250, "T02_BIIP_TECH"),
    ("PMB", f'(co:"Physics in Medicine" OR jr:"Physics in Medicine" OR jr:"Phys. Med. Biol") AND {DATE_WIN}', 1, 200, "T02_BIIP_TECH"),
    ("BOE", f'(co:"Biomedical Optics Express" OR jr:"Biomedical Optics Express") AND {DATE_WIN}', 1, 200, "T02_BIIP_TECH"),
    ("Optica_Light", f'(co:Optica OR jr:Optica OR co:"Light: Science" OR jr:"Light: Science") AND (all:microscopy OR all:biomedical OR all:imaging OR all:optical OR all:tomography OR all:fluorescence OR all:tissue OR all:cell OR all:photoacoustic OR all:endoscopy) AND {DATE_WIN}', 1, 200, "T02_BIIP_TECH"),

    # --- Theme 1, 7, 8, 11: Biosignals, Neural, Wearables, Health Informatics ---
    ("IEEE_TBME", f'(co:"Transactions on Biomedical Engineering" OR jr:"Transactions on Biomedical Engineering" OR co:TBME OR jr:TBME OR jr:"Trans. Biomed. Eng") AND {DATE_WIN}', 1, 250, "T01_BSP"),
    ("IEEE_TNSRE", f'(co:"Neural Systems and Rehabilitation" OR jr:"Neural Systems and Rehabilitation" OR co:TNSRE OR jr:TNSRE OR jr:"Trans. Neural Syst") AND {DATE_WIN}', 1, 200, "T07_NRE"),
    ("JNE", f'(co:"Journal of Neural Engineering" OR jr:"Journal of Neural Engineering") AND {DATE_WIN}', 1, 200, "T07_NRE"),
    ("IEEE_JBHI", f'(co:"Biomedical and Health Informatics" OR jr:"Biomedical and Health Informatics" OR co:JBHI OR jr:JBHI OR jr:"J. Biomed. Health") AND {DATE_WIN}', 1, 250, "T11_BHI"),
    ("npjDM_JAMIA", f'(co:"npj Digital Medicine" OR jr:"npj Digital Medicine" OR co:JAMIA OR jr:JAMIA OR co:"American Medical Informatics") AND {DATE_WIN}', 1, 200, "T11_BHI"),
    ("MobiCom_MobiSys_SenSys", "(co:MobiCom OR co:MobiSys OR co:SenSys OR jr:MobiCom OR jr:MobiSys OR jr:SenSys) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:ECG OR all:PPG OR all:EEG OR all:EMG OR all:wearable OR all:health OR all:vital OR all:sleep OR all:respiration OR all:sensing OR all:heart OR all:clinical OR all:medical OR all:gait)", 1, 200, "T08_BSWS"),
    ("IMWUT_UbiComp", '(co:IMWUT OR jr:IMWUT OR co:UbiComp OR jr:UbiComp OR jr:"Interactive, Mobile, Wearable" OR jr:"Interact. Mob. Wearable") AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:ECG OR all:PPG OR all:EEG OR all:EMG OR all:wearable OR all:health OR all:vital OR all:sleep OR all:respiration OR all:sensing OR all:heart OR all:clinical OR all:medical OR all:gait)', 1, 250, "T08_BSWS"),

    # --- Theme 6, 9, 10: Cardiopulmonary, Biomechanics, Robotics, Therapeutic Systems ---
    ("ICRA_BME", "(co:ICRA OR jr:ICRA) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:surgical OR all:surgery OR all:catheter OR all:needle OR all:endoscopy OR all:laparoscopic OR all:exoskeleton OR all:prosthesis OR all:prosthetic OR all:biomechanics OR all:rehabilitation OR all:organ OR all:tissue OR all:ultrasound OR all:medical)", 2, 250, "T09_BRB"),
    ("IROS_BME", "(co:IROS OR jr:IROS) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:surgical OR all:surgery OR all:catheter OR all:needle OR all:endoscopy OR all:laparoscopic OR all:exoskeleton OR all:prosthesis OR all:prosthetic OR all:biomechanics OR all:rehabilitation OR all:organ OR all:tissue OR all:ultrasound OR all:medical)", 1, 250, "T09_BRB"),
    ("RSS_CoRL_BME", "(co:RSS OR co:CoRL OR jr:RSS OR jr:CoRL) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:surgical OR all:surgery OR all:catheter OR all:needle OR all:endoscopy OR all:exoskeleton OR all:prosthesis OR all:biomechanics OR all:rehabilitation OR all:tissue OR all:medical)", 1, 200, "T09_BRB"),
    ("TRO_IJRR_SciRob_TMRB", f'(co:"Transactions on Robotics" OR jr:"Transactions on Robotics" OR co:"T-RO" OR co:IJRR OR jr:IJRR OR co:"Science Robotics" OR jr:"Science Robotics" OR co:"Medical Robotics and Bionics" OR jr:"Medical Robotics and Bionics" OR co:TMRB OR jr:TMRB) AND {DATE_WIN}', 1, 250, "T09_BRB"),
    ("CMAME_BME", f'(co:CMAME OR jr:CMAME OR co:"Computer Methods in Applied Mechanics" OR jr:"Computer Methods in Applied Mechanics") AND (all:hemodynamics OR all:cardiovascular OR all:cardiac OR all:blood OR all:arterial OR all:biomechanics OR all:tissue OR all:aorta OR all:coronary OR all:ventricle OR all:pulmonary OR all:medical OR all:organ) AND {DATE_WIN}', 1, 200, "T06_CPS"),
    ("JBiomech_ABME_BMMB", f'(co:"Journal of Biomechanics" OR jr:"Journal of Biomechanics" OR co:"Annals of Biomedical Engineering" OR jr:"Annals of Biomedical Engineering" OR co:"Biomechanics and Modeling" OR jr:"Biomechanics and Modeling") AND {DATE_WIN}', 1, 200, "T09_BRB"),

    # --- Theme 5 & CNS Flagships ---
    ("CNS_BioMed_Flagship", f'(co:"Nature Biomedical Engineering" OR jr:"Nature Biomedical Engineering" OR co:"Nature Methods" OR jr:"Nature Methods" OR co:"Nature Biotechnology" OR jr:"Nature Biotechnology" OR co:"Nature Medicine" OR jr:"Nature Medicine" OR co:"Science Translational Medicine" OR jr:"Science Translational Medicine") AND {DATE_WIN}', 1, 250, ""),
    ("NatMI_NatCS_NatPhot", f'(co:"Nature Machine Intelligence" OR jr:"Nature Machine Intelligence" OR co:"Nature Computational Science" OR jr:"Nature Computational Science" OR co:"Nature Photonics" OR jr:"Nature Photonics") AND {DATE_WIN}', 1, 250, ""),
    ("Nature_Comm_BME", f'(co:"Nature Communications" OR jr:"Nature Communications") AND (all:medical OR all:biomedical OR all:clinical OR all:MRI OR all:CT OR all:EEG OR all:ECG OR all:"single-cell" OR all:genomic OR all:protein OR all:neural OR all:microscopy OR all:pathology OR all:surgical OR all:cardiac OR all:hemodynamic OR all:wearable OR all:radiotherapy) AND {DATE_WIN}', 2, 250, ""),
    ("SciAdv_PNAS_BME", f'(co:"Science Advances" OR jr:"Science Advances" OR co:PNAS OR jr:PNAS OR jr:"Proc. Natl. Acad. Sci") AND (all:medical OR all:biomedical OR all:clinical OR all:MRI OR all:EEG OR all:ECG OR all:"single-cell" OR all:genomic OR all:protein OR all:neural OR all:microscopy OR all:pathology OR all:cardiac OR all:hemodynamic OR all:wearable OR all:surgical) AND {DATE_WIN}', 1, 250, ""),
    ("Nature_Science_Cell_JR", '(jr:Nature OR jr:Science OR jr:Cell) AND (jr:2025 OR jr:2026) AND (all:biomedical OR all:medical OR all:clinical OR all:"single-cell" OR all:protein OR all:genomic OR all:neural OR all:MRI OR all:microscopy OR all:pathology OR all:cardiac OR all:surgical)', 1, 200, ""),
    ("Bioinf_ISMB_RECOMB", f'(co:Bioinformatics OR jr:Bioinformatics OR co:ISMB OR jr:ISMB OR co:RECOMB OR jr:RECOMB) AND {DATE_WIN}', 2, 250, "T05_CSB"),
    ("CompBio_Journals", f'(co:"Genome Research" OR jr:"Genome Research" OR co:"Cell Systems" OR jr:"Cell Systems" OR co:"Nucleic Acids Research" OR jr:"Nucleic Acids Research" OR co:"Computational Biology and Bioinformatics" OR jr:"Computational Biology and Bioinformatics" OR co:TCBB OR jr:TCBB) AND {DATE_WIN}', 1, 200, "T05_CSB"),

    # --- Tier 3 CCF-A BME-filtered ---
    ("NeurIPS_BME_Med", "(co:NeurIPS OR jr:NeurIPS) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:MRI OR all:CT OR all:ultrasound OR all:ECG OR all:EEG OR all:BCI OR all:surgical OR all:radiotherapy OR all:hemodynamic OR all:clinical OR all:medical OR all:pathology OR all:microscopy)", 2, 250, ""),
    ("NeurIPS_BME_Bio", '(co:NeurIPS OR jr:NeurIPS) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:"single-cell" OR all:scRNA OR all:"spatial transcriptomics" OR all:protein OR all:genomic OR all:antibody OR all:RNA)', 1, 250, "T05_CSB"),
    ("ICML_BME_Med", "(co:ICML OR jr:ICML) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:MRI OR all:CT OR all:ultrasound OR all:ECG OR all:EEG OR all:BCI OR all:surgical OR all:radiotherapy OR all:hemodynamic OR all:clinical OR all:medical OR all:pathology OR all:microscopy)", 2, 250, ""),
    ("ICML_BME_Bio", '(co:ICML OR jr:ICML) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:"single-cell" OR all:scRNA OR all:"spatial transcriptomics" OR all:protein OR all:genomic OR all:antibody OR all:RNA)', 1, 250, "T05_CSB"),
    ("ICLR_BME_Med", "(co:ICLR OR jr:ICLR) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:MRI OR all:CT OR all:ultrasound OR all:ECG OR all:EEG OR all:BCI OR all:surgical OR all:radiotherapy OR all:hemodynamic OR all:clinical OR all:medical OR all:pathology OR all:microscopy)", 2, 250, ""),
    ("ICLR_BME_Bio", '(co:ICLR OR jr:ICLR) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:"single-cell" OR all:scRNA OR all:"spatial transcriptomics" OR all:protein OR all:genomic OR all:antibody OR all:RNA)', 1, 250, "T05_CSB"),
    ("CVPR_BME", "(co:CVPR OR jr:CVPR) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:MRI OR all:CT OR all:ultrasound OR all:surgical OR all:endoscopy OR all:pathology OR all:microscopy OR all:medical OR all:retinal OR all:radiology OR all:histopathology OR all:cell)", 2, 250, "T03_MIC"),
    ("ICCV_BME", "(co:ICCV OR jr:ICCV) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:MRI OR all:CT OR all:ultrasound OR all:surgical OR all:endoscopy OR all:pathology OR all:microscopy OR all:medical OR all:retinal OR all:radiology OR all:histopathology OR all:cell)", 2, 250, "T03_MIC"),
    ("SIGGRAPH_Sys_BME", "(co:SIGGRAPH OR co:ASPLOS OR co:PPoPP OR co:SC25 OR co:SC26 OR co:OSDI OR co:SOSP) AND (co:2025 OR co:2026 OR co:SC25 OR co:SC26) AND (all:biomedical OR all:medical OR all:surgical OR all:tissue OR all:biomechanics OR all:genomic OR all:sequencing OR all:protein OR all:molecular OR all:cardiac OR all:blood OR all:MRI OR all:ultrasound)", 1, 200, ""),

    # --- Cross-Venue High-Recall Sweeps for Sparse EMBC Themes (T01, T02, T06, T07, T08, T10, T11) ---
    ("CrossVenue_T06_T10", '(all:hemodynamics OR all:cardiovascular OR all:radiotherapy OR all:dosimetry OR all:"blood flow" OR all:insulin OR all:glucose OR all:anesthesia OR all:ablation OR all:ventilator OR all:arrhythmia) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (co:accepted OR co:published OR co:"to appear" OR jr:2025 OR jr:2026)', 2, 250, "T06_CPS"),
    ("CrossVenue_T01_T07", '(all:EEG OR all:ECG OR all:PPG OR all:EMG OR all:ECoG OR all:SEEG OR all:"brain-computer interface" OR all:"spike sorting" OR all:Neuropixels OR all:neuromodulation) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (co:accepted OR co:published OR co:"to appear" OR jr:2025 OR jr:2026)', 2, 250, "T01_BSP"),
    ("CrossVenue_T08_T11", '(all:wearable OR all:"vital sign" OR all:"blood pressure" OR all:EHR OR all:ICU OR all:sepsis OR all:FHIR OR all:DICOM OR all:"sleep apnea") AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (co:accepted OR co:published OR co:"to appear" OR jr:2025 OR jr:2026)', 2, 250, "T08_BSWS"),
    ("CrossVenue_T02_Physics", '(all:"k-space" OR all:"MRI reconstruction" OR all:"CT reconstruction" OR all:CBCT OR all:beamforming OR all:photoacoustic OR all:"optical coherence tomography" OR all:"super-resolution microscopy") AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (co:accepted OR co:published OR co:"to appear" OR jr:2025 OR jr:2026)', 2, 250, "T02_BIIP_TECH"),

    # --- Round-2 Targeted Sparse-Theme Boosters (T06_CPS, T07_NRE, T08_BSWS, T09_BRB, T10_TDST) ---
    ("R2_NeurIPS_Sparse", '(co:NeurIPS OR jr:NeurIPS) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:wearable OR all:PPG OR all:EMG OR all:ECoG OR all:SEEG OR all:Neuropixels OR all:"spike sorting" OR all:"neural decoding" OR all:exoskeleton OR all:prosthesis OR all:biomechanics OR all:rehabilitation OR all:gait OR all:insulin OR all:glucose OR all:anesthesia OR all:cardiovascular OR all:cardiac OR all:respiratory)', 1, 250, ""),
    ("R2_ICML_Sparse", '(co:ICML OR jr:ICML) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:wearable OR all:PPG OR all:EMG OR all:ECoG OR all:SEEG OR all:Neuropixels OR all:"spike sorting" OR all:"neural decoding" OR all:exoskeleton OR all:prosthesis OR all:biomechanics OR all:rehabilitation OR all:gait OR all:insulin OR all:glucose OR all:anesthesia OR all:cardiovascular OR all:cardiac OR all:respiratory)', 1, 250, ""),
    ("R2_ICLR_Sparse", '(co:ICLR OR jr:ICLR) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:wearable OR all:PPG OR all:EMG OR all:ECoG OR all:SEEG OR all:Neuropixels OR all:"spike sorting" OR all:"neural decoding" OR all:exoskeleton OR all:prosthesis OR all:biomechanics OR all:rehabilitation OR all:gait OR all:insulin OR all:glucose OR all:anesthesia OR all:cardiovascular OR all:cardiac OR all:respiratory)', 1, 250, ""),
    ("R2_ICRA_IROS_Expanded", "(co:ICRA OR co:IROS OR jr:ICRA OR jr:IROS) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (all:assistive OR all:gait OR all:tendon OR all:continuum OR all:orthopedic OR all:spine OR all:knee OR all:ankle OR all:stroke OR all:myoelectric OR all:EMG OR all:wearable OR all:laparoscopy OR all:biopsy OR all:suture OR all:suturing OR all:palpation)", 2, 250, "T09_BRB"),
    ("R2_CPS_Cardiac_Pulm", '(all:myocardium OR all:aorta OR all:coronary OR all:ventricle OR all:atrial OR all:electrophysiology OR all:arterial OR all:pulmonary OR all:spirometry OR all:respiratory OR all:echocardiography) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (co:MICCAI OR co:ISBI OR co:MIDL OR co:IPMI OR co:TMI OR co:"Medical Image Analysis" OR co:TBME OR co:CMAME OR co:NeurIPS OR co:ICLR OR co:ICML OR co:CVPR OR jr:2025 OR jr:2026)', 2, 250, "T06_CPS"),
    ("R2_TDST_Therapy_Diag", '(all:radiotherapy OR all:IMRT OR all:VMAT OR all:brachytherapy OR all:proton OR all:dosimetry OR all:dose OR all:HIFU OR all:ablation OR all:insulin OR all:glucose OR all:pancreas OR all:anesthesia OR all:vasopressor OR all:pharmacokinetic) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026) AND (co:MICCAI OR co:ISBI OR co:"Medical Physics" OR co:"Physics in Medicine" OR co:TBME OR co:JBHI OR co:TMI OR co:NeurIPS OR co:ICML OR co:ICLR OR jr:2025 OR jr:2026)', 2, 250, "T10_TDST"),
    ("R2_Wearable_Ubiquitous", '(all:smartwatch OR all:earable OR all:"smart ring" OR all:cuffless OR all:rPPG OR all:PPG OR all:ballistocardiography OR all:photoplethysmography OR all:accelerometer OR all:IMU OR all:"radar sensing" OR all:"mmWave") AND (all:health OR all:vital OR all:heart OR all:respiration OR all:blood OR all:sleep OR all:gait OR all:clinical OR all:medical) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 2, 250, "T08_BSWS"),
    ("R2_Neural_BCI_Rehab", '(all:"brain-computer" OR all:"motor imagery" OR all:ECoG OR all:SEEG OR all:Neuropixels OR all:"spike sorting" OR all:intracortical OR all:neuromodulation OR all:"deep brain stimulation" OR all:TMS OR all:tDCS OR all:neuroprosthesis OR all:neurorehabilitation OR all:cochlear) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 2, 250, "T07_NRE"),
    ("R2_Biomech_Robotics_All", '(all:exoskeleton OR all:prosthesis OR all:prosthetic OR all:orthosis OR all:musculoskeletal OR all:biomechanics OR all:"soft tissue" OR all:"needle steering" OR all:"surgical robot" OR all:dVRK OR all:"da Vinci" OR all:catheter) AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 2, 250, "T09_BRB"),
    ("R2_MedIA_Deep", f'(co:"Medical Image Analysis" OR jr:"Medical Image Analysis") AND (co:2025 OR co:2026 OR jr:2025 OR jr:2026)', 2, 250, "T03_MIC"),
]

ROUND2_QUERY_NAMES = [q[0] for q in QUERY_SPECS if q[0].startswith("R2_")]


# ---------------------------------------------------------------------------
# Rate-limited arXiv API fetcher
# ---------------------------------------------------------------------------
def fetch_arxiv_page(search_query: str, start: int = 0, max_results: int = 250) -> tuple[int, list[dict[str, Any]]]:
    global _LAST_ARXIV_TS
    params = urllib.parse.urlencode({
        "search_query": search_query,
        "start": start,
        "max_results": max_results,
        "sortBy": "lastUpdatedDate",
        "sortOrder": "descending",
    })
    url = f"https://export.arxiv.org/api/query?{params}"

    data: bytes | None = None
    for attempt in range(4):
        with _ARXIV_LOCK:
            now = time.monotonic()
            wait = ARXIV_API_MIN_INTERVAL - (now - _LAST_ARXIV_TS)
            if wait > 0:
                time.sleep(wait)
            _LAST_ARXIV_TS = time.monotonic()

        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "BME-Bench-ArxivHarvester/1.0 (mailto:bmebench@example.org)"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            break
        except urllib.error.HTTPError as e:
            backoff = 15 * (attempt + 1) if e.code in (429, 500, 502, 503, 504) else 5
            log(f"arXiv HTTP {e.code} on start={start} attempt={attempt+1}; sleeping {backoff}s")
            time.sleep(backoff)
        except Exception as e:
            backoff = 10 * (attempt + 1)
            log(f"arXiv error ({type(e).__name__}: {e}) on start={start} attempt={attempt+1}; sleeping {backoff}s")
            time.sleep(backoff)

    if not data:
        return 0, []

    try:
        root = ET.fromstring(data)
    except Exception as e:
        log(f"XML parse error: {e}")
        return 0, []

    total = int(root.findtext("os:totalResults", "0", NS) or "0")
    rows: list[dict[str, Any]] = []
    for entry in root.findall("a:entry", NS):
        raw_id = (entry.findtext("a:id", "", NS) or "").strip()
        m_id = re.search(r"/abs/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?|[a-z\-]+/[0-9]+(?:v\d+)?)", raw_id)
        if not m_id:
            continue
        arxiv_id_ver = m_id.group(1)
        arxiv_id_base = re.sub(r"v\d+$", "", arxiv_id_ver)

        title = " ".join((entry.findtext("a:title", "", NS) or "").split())
        summary = " ".join((entry.findtext("a:summary", "", NS) or "").split())
        comment = " ".join((entry.findtext("ax:comment", "", NS) or "").split())
        journal_ref = " ".join((entry.findtext("ax:journal_ref", "", NS) or "").split())
        doi = (entry.findtext("ax:doi", "", NS) or "").strip().lower()
        published = (entry.findtext("a:published", "", NS) or "").strip()
        updated = (entry.findtext("a:updated", "", NS) or "").strip()

        pdf_url = f"https://arxiv.org/pdf/{arxiv_id_ver}.pdf"
        rows.append({
            "arxiv_id_base": arxiv_id_base,
            "arxiv_id_ver": arxiv_id_ver,
            "title": title,
            "abstract": summary,
            "comment": comment,
            "journal_ref": journal_ref,
            "doi": doi,
            "published": published,
            "updated": updated,
            "pdf_url": pdf_url,
        })
    return total, rows


# ---------------------------------------------------------------------------
# Phase 1: Discovery across all arXiv queries
# ---------------------------------------------------------------------------
def discover_candidates(selected_queries: list[str] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_arxiv_id: dict[str, dict[str, Any]] = {}
    by_norm_title: set[str] = set()

    stats = {
        "api_requests": 0,
        "raw_entries_scanned": 0,
        "unique_entries_scanned": 0,
        "rejected_no_venue_or_year": 0,
        "rejected_title_or_non_bme": 0,
        "matched_candidates": 0,
        "matched_with_hint_repo": 0,
        "matched_without_hint_repo": 0,
        "query_hits": {},
    }
    seen_raw_ids: set[str] = set()

    for qname, query_str, max_pages, page_size, q_theme in QUERY_SPECS:
        if selected_queries and qname not in selected_queries:
            continue
        q_scanned = 0
        q_matched = 0
        q_total = 0
        for page in range(max_pages):
            start = page * page_size
            total, entries = fetch_arxiv_page(query_str, start=start, max_results=page_size)
            stats["api_requests"] += 1
            if page == 0:
                q_total = total
            if not entries:
                break
            stats["raw_entries_scanned"] += len(entries)
            q_scanned += len(entries)

            for e in entries:
                aid = e["arxiv_id_base"]
                if aid in seen_raw_ids:
                    continue
                seen_raw_ids.add(aid)
                stats["unique_entries_scanned"] += 1

                parsed = parse_venue_and_year(
                    e["comment"], e["journal_ref"], e["published"], e["updated"], doi=e["doi"]
                )
                if not parsed:
                    stats["rejected_no_venue_or_year"] += 1
                    continue
                venue, pub_year, proof = parsed
                if pub_year not in (2025, 2026) or venue not in core.VENUE_TIERS:
                    stats["rejected_no_venue_or_year"] += 1
                    continue

                title = html.unescape(e["title"]).strip()
                if not title or len(title) < 14 or core.REJECT_TITLE_RE.search(title):
                    stats["rejected_title_or_non_bme"] += 1
                    continue

                # Broad venue BME filter BEFORE adding to candidate queue
                if venue not in core.PURE_BME_VENUES:
                    pre_blob = title + " " + e["abstract"]
                    if not core.BME_BROAD_FILTER_RE.search(pre_blob):
                        stats["rejected_title_or_non_bme"] += 1
                        continue

                nt = core.norm_title(title)
                if nt in by_norm_title:
                    continue
                by_norm_title.add(nt)

                hint_repos = extract_hint_repos(e["abstract"], e["comment"])
                hint_theme = infer_hint_theme(title, e["abstract"], venue, q_theme)

                cand = {
                    "arxiv_id": e["arxiv_id_ver"],
                    "arxiv_id_base": aid,
                    "title": title,
                    "venue": venue,
                    "venue_tier": core.VENUE_TIERS[venue],
                    "pub_year": pub_year,
                    "pdf_url": e["pdf_url"],
                    "doi": e["doi"],
                    "abstract": e["abstract"][:1600],
                    "comment": e["comment"][:400],
                    "journal_ref": e["journal_ref"][:250],
                    "proof": proof,
                    "hint_repos": hint_repos,
                    "hint_theme": hint_theme,
                    "query_name": qname,
                }
                by_arxiv_id[aid] = cand
                q_matched += 1

            if start + len(entries) >= total:
                break

        stats["query_hits"][qname] = {"total_results": q_total, "scanned": q_scanned, "matched_new": q_matched}
        log(f"[DISCOVER] {qname:<24} total={q_total:>5} scanned={q_scanned:>4} matched_new={q_matched:>4} | cum_cands={len(by_arxiv_id)}")

    cands = list(by_arxiv_id.values())

    # Priority ordering (Rule 6):
    # 1. Candidates with explicit github.com/gitlab.com in abstract/comment FIRST
    # 2. Within each priority group, sort Tier1/Tier2 ahead of Tier3, and interleave themes/venues
    tier_rank = {"Tier1-CNS": 0, "Tier1-CNS-Broad": 1, "Tier2-BME": 2, "Tier3-CCFA": 3}
    cands.sort(key=lambda c: (
        0 if c["hint_repos"] else 1,
        tier_rank.get(c["venue_tier"], 4),
        0 if c["pub_year"] == 2026 else 1,
        c["venue"],
        c["arxiv_id"],
    ))

    stats["matched_candidates"] = len(cands)
    stats["matched_with_hint_repo"] = sum(1 for c in cands if c["hint_repos"])
    stats["matched_without_hint_repo"] = len(cands) - stats["matched_with_hint_repo"]

    # Persist discovered candidates for audit/resume
    CANDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CANDS_PATH.open("w", encoding="utf-8") as fp:
        for c in cands:
            fp.write(json.dumps(c, ensure_ascii=False) + "\n")
    log(
        f"[DISCOVER DONE] api_reqs={stats['api_requests']} unique_scanned={stats['unique_entries_scanned']} "
        f"matched={stats['matched_candidates']} (with_hint_repo={stats['matched_with_hint_repo']}, "
        f"pdf_only={stats['matched_without_hint_repo']})"
    )
    return cands, stats


# ---------------------------------------------------------------------------
# Phase 2: 16-Thread Parallel Verification
# ---------------------------------------------------------------------------
def verify_candidates(
    cands: list[dict[str, Any]],
    max_workers: int = 16,
    discover_stats: dict[str, Any] | None = None,
    t0: float | None = None,
) -> dict[str, Any]:
    global _LAST_DEDUP_REFRESH_TS, _LAST_PDF_START_TS

    seen_repos, seen_titles, seen_dois = core.load_dedup_state()
    _LAST_DEDUP_REFRESH_TS = time.monotonic()

    # Thread-safe local copies mutated only under _DEDUP_LOCK
    shared_repos = set(seen_repos)
    shared_titles = set(seen_titles)
    shared_dois = set(seen_dois)

    in_flight_slugs: set[str] = set()

    vstats: dict[str, Any] = {
        "attempted": 0,
        "skipped_existing": 0,
        "verified_new": 0,
        "verified_from_hint_repo": 0,
        "verified_from_pdf_only": 0,
        "failed_or_no_repo": 0,
        "by_venue": Counter(),
        "by_year": Counter(),
        "by_tier": Counter(),
        "by_hint_theme": Counter(),
    }
    stats_lock = threading.Lock()
    total_cands = len(cands)

    def refresh_dedup_if_needed() -> None:
        global _LAST_DEDUP_REFRESH_TS
        now = time.monotonic()
        if now - _LAST_DEDUP_REFRESH_TS < 10.0:
            return
        with _DEDUP_LOCK:
            if time.monotonic() - _LAST_DEDUP_REFRESH_TS < 10.0:
                return
            r2, t2, d2 = core.load_dedup_state()
            shared_repos.update(r2)
            shared_titles.update(t2)
            shared_dois.update(d2)
            _LAST_DEDUP_REFRESH_TS = time.monotonic()

    def process_one(cand: dict[str, Any]) -> None:
        global _LAST_PDF_START_TS
        refresh_dedup_if_needed()

        nt = core.norm_title(cand["title"])
        doi = (cand.get("doi") or "").strip().lower()
        slug = core.make_slug(cand["venue"], int(cand["pub_year"]), cand["title"])
        pdir = core.PREFETCH_ROOT / slug

        with _DEDUP_LOCK:
            if nt in shared_titles or (doi and doi in shared_dois) or slug in in_flight_slugs:
                with stats_lock:
                    vstats["skipped_existing"] += 1
                return
            # Avoid clobbering another concurrent subagent's existing prefetched directory
            if pdir.exists():
                with stats_lock:
                    vstats["skipped_existing"] += 1
                return
            in_flight_slugs.add(slug)
            local_repos = set(shared_repos)
            local_titles = set(shared_titles)

        try:
            # Gentle stagger on PDF download start (~3.3/sec max across 16 threads)
            with _PDF_START_LOCK:
                now = time.monotonic()
                wait = PDF_START_MIN_INTERVAL - (now - _LAST_PDF_START_TS)
                if wait > 0:
                    time.sleep(wait)
                _LAST_PDF_START_TS = time.monotonic()

            rec = core.verify_and_store_seed(
                cand=cand,
                source_channel=SOURCE_CHANNEL,
                local_seen_repos=local_repos,
                local_seen_titles=local_titles,
                min_pages=5,
            )

            with stats_lock:
                vstats["attempted"] += 1
                if rec:
                    vstats["verified_new"] += 1
                    if cand.get("hint_repos"):
                        vstats["verified_from_hint_repo"] += 1
                    else:
                        vstats["verified_from_pdf_only"] += 1
                    vstats["by_venue"][rec["venue"]] += 1
                    vstats["by_year"][str(rec["pub_year"])] += 1
                    vstats["by_tier"][rec["venue_tier"]] += 1
                    vstats["by_hint_theme"][rec.get("hint_theme") or "UNSET"] += 1
                    with _DEDUP_LOCK:
                        shared_repos.add(core.norm_repo(rec["repo_url"]))
                        shared_titles.add(nt)
                        if doi:
                            shared_dois.add(doi)
                    log(
                        f"[VERIFIED #{vstats['verified_new']}] [{rec['pub_year']}] {rec['venue']} "
                        f"({rec['hint_theme']}) | {rec['repo_url']} | {rec['title'][:75]}"
                    )
                else:
                    vstats["failed_or_no_repo"] += 1

                done = vstats["attempted"] + vstats["skipped_existing"]
                if done % 50 == 0 or done == total_cands:
                    log(
                        f"[PROGRESS] {done}/{total_cands} | verified={vstats['verified_new']} "
                        f"(hint={vstats['verified_from_hint_repo']}, pdf_only={vstats['verified_from_pdf_only']}) "
                        f"| skipped={vstats['skipped_existing']} | failed={vstats['failed_or_no_repo']}"
                    )
                    if discover_stats is not None and (done % 100 == 0 or done == total_cands):
                        snapshot = {
                            "attempted": vstats["attempted"],
                            "skipped_existing": vstats["skipped_existing"],
                            "verified_new": vstats["verified_new"],
                            "verified_from_hint_repo": vstats["verified_from_hint_repo"],
                            "verified_from_pdf_only": vstats["verified_from_pdf_only"],
                            "failed_or_no_repo": vstats["failed_or_no_repo"],
                            "by_venue": dict(vstats["by_venue"].most_common()),
                            "by_year": dict(sorted(vstats["by_year"].items())),
                            "by_tier": dict(vstats["by_tier"].most_common()),
                            "by_hint_theme": dict(vstats["by_hint_theme"].most_common()),
                        }
                        write_summary(discover_stats, snapshot, time.monotonic() - (t0 or time.monotonic()), status="running")
        except Exception as e:
            with stats_lock:
                vstats["attempted"] += 1
                vstats["failed_or_no_repo"] += 1
            log(f"[ERR] {cand.get('arxiv_id')}: {type(e).__name__}: {e}")
        finally:
            with _DEDUP_LOCK:
                in_flight_slugs.discard(slug)

    log(f"[VERIFY START] total_cands={total_cands} max_workers={max_workers} pre_existing_seeds={len(shared_titles)}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(process_one, c) for c in cands]
        for fut in concurrent.futures.as_completed(futs):
            try:
                fut.result()
            except Exception as e:
                log(f"[FUT ERR] {e}")

    return {
        "attempted": vstats["attempted"],
        "skipped_existing": vstats["skipped_existing"],
        "verified_new": vstats["verified_new"],
        "verified_from_hint_repo": vstats["verified_from_hint_repo"],
        "verified_from_pdf_only": vstats["verified_from_pdf_only"],
        "failed_or_no_repo": vstats["failed_or_no_repo"],
        "by_venue": dict(vstats["by_venue"].most_common()),
        "by_year": dict(sorted(vstats["by_year"].items())),
        "by_tier": dict(vstats["by_tier"].most_common()),
        "by_hint_theme": dict(vstats["by_hint_theme"].most_common()),
    }


def compute_cumulative_arxiv_pool() -> dict[str, Any]:
    if not core.VERIFIED_JSONL.exists():
        return {"total_arxiv_verified": 0}
    rows = []
    for ln in core.VERIFIED_JSONL.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
            if r.get("source_channel") == SOURCE_CHANNEL:
                rows.append(r)
        except Exception:
            pass
    return {
        "total_arxiv_verified": len(rows),
        "by_year": dict(sorted(Counter(str(r.get("pub_year")) for r in rows).items())),
        "by_tier": dict(Counter(r.get("venue_tier", "") for r in rows).most_common()),
        "by_venue": dict(Counter(r.get("venue", "") for r in rows).most_common()),
        "by_hint_theme": dict(Counter(r.get("hint_theme") or "UNSET" for r in rows).most_common()),
    }


def write_summary(
    discover_stats: dict[str, Any],
    verify_stats: dict[str, Any],
    elapsed_s: float,
    status: str = "completed",
) -> None:
    prev = {}
    if SUMMARY_PATH.exists():
        try:
            prev = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    summary = {
        "worker": "worker_arxiv_bme_2025_2026",
        "status": status,
        "source_channel": SOURCE_CHANNEL,
        "updated_utc": core.utc_now(),
        "elapsed_seconds": round(elapsed_s, 1),
        "cumulative_arxiv_pool": compute_cumulative_arxiv_pool(),
        "last_run_discovery": discover_stats,
        "last_run_verification": verify_stats,
        "round1_discovery": prev.get("round1_discovery") or prev.get("discovery") or discover_stats,
        "round1_verification": prev.get("round1_verification") or prev.get("verification") or verify_stats,
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SUMMARY_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(SUMMARY_PATH)
    if status == "completed":
        log(f"[SUMMARY WRITTEN] {SUMMARY_PATH}")


def run_selftest() -> None:
    cases = [
        # (comment, jr, pub, upd, doi, expected_venue, expected_year)
        ("Published in MICCAI 2026", "Medical Image Computing and Computer Assisted Intervention - MICCAI 2026, LNCS", "2026-07-01", "2026-12-20", "", "MICCAI", 2026),
        ("Accepted at MICCAI 2025", "", "2025-06-15", "2025-07-01", "", "MICCAI", 2025),
        ("Published in MICCAI 2026 (Early Accept). Code: https://github.com/a/b", "", "2026-06-01", "2026-08-01", "", "MICCAI", 2026),
        ("MICCAI 2026", "", "2026-07-01", "2026-07-10", "", "MICCAI", 2026),
        ("Published at MLMI@MICCAI 2025", "", "2025-08-01", "2025-08-01", "", None, None),
        ("MICCAI FLARE 2025", "", "2025-09-01", "2025-09-01", "", None, None),
        ("Accepted at the Thoracic Image Analysis (TIA) Workshop, MICCAI 2026", "", "2026-09-01", "2026-09-01", "", None, None),
        ("Accepted at Learn2Reg 2026, MICCAI 2026. To appear in PMLR.", "", "2026-09-01", "2026-09-01", "", None, None),
        ("Accepted at STACOM 2026, held in conjunction with MICCAI 2026.", "", "2026-09-01", "2026-09-01", "", None, None),
        ("12 pages; BraTS 2026 Challenge, MICCAI 2026", "", "2026-09-01", "2026-09-01", "", None, None),
        ("Accepted for publication in the MICCAI 2026 Satellite Event", "", "2026-09-01", "2026-09-01", "", None, None),
        ("13 pages. Extended version of CMSA-Net (MICCAI 2026). Submitted to Medical Image Analysis", "", "2026-10-01", "2026-10-01", "", None, None),
        ("Preprint submitted to Medical Image Analysis. Challenge results presented at CHIMERA workshop, MICCAI 2025.", "", "2026-08-01", "2026-08-01", "", None, None),
        ("16 pages. Published in Medical Image Analysis", "Medical Image Analysis 105 (2025) 103677", "2024-11-01", "2025-07-01", "", "Medical Image Analysis", 2025),
        ("", "Medical Image Analysis (2026), Article 104281", "2025-05-01", "2026-06-01", "", "Medical Image Analysis", 2026),
        ("Submitted to IEEE Transactions on Medical Imaging, 2026.", "", "2026-03-01", "2026-03-01", "", None, None),
        ("This paper has been sumbmitted to IEEE Transactions on Medical Imaging (TMI), March 2026", "", "2026-03-01", "2026-03-01", "", None, None),
        ("Accepted by Transactions on Medical Imaging (TMI)", "", "2025-04-01", "2026-12-17", "", "IEEE TMI", 2026),
        ("Accepted by Transactions on Medical Imaging (TMI)", "", "2024-04-01", "2025-02-01", "", None, None),
        ("Accepted by IEEE Transactions on Medical Imaging", "", "2024-04-01", "2025-02-01", "10.1109/TMI.2025.3512345", "IEEE TMI", 2025),
        ("5 pages, 2 figures. Preprint, under review at IEEE ISBI 2027", "", "2026-12-24", "2026-12-24", "", None, None),
        ("Published in IEEE ISBI 2026. 5 pages", "2026 IEEE 23rd International Symposium on Biomedical Imaging (ISBI)", "2026-01-15", "2026-12-23", "", "ISBI", 2026),
        ("Accepted for publication in Nature Communications Earth & Environment", "", "2026-06-01", "2026-12-17", "", None, None),
        ("Published in Nature Communications (2025)", "", "2025-01-01", "2025-08-01", "", "Nature Communications", 2025),
        ("Published in proceedings of ICONIP 2026, Springer Nature", "ICONIP 2026, Springer Nature", "2026-06-01", "2026-10-01", "", None, None),
        ("Under review at CoLM 2026; companion to Nature Matters Arising", "", "2026-06-01", "2026-06-01", "", None, None),
        ("Accepted at the 2026 IEEE International Conference on Bioinformatics and Biomedicine (BIBM)", "", "2026-10-01", "2026-12-23", "", None, None),
        ("Accepted in Bioinformatics (2025)", "", "2025-02-01", "2025-06-01", "", "Bioinformatics", 2025),
        ("Accepted in BMC Bioinformatics 2025", "", "2025-02-01", "2025-06-01", "", None, None),
        ("Accepted at ICRA 2026", "", "2026-02-01", "2026-02-01", "", "ICRA", 2026),
        ("Accepted to the ICRA 2026 RASEI Workshop", "", "2026-03-01", "2026-03-01", "", None, None),
        ("Accepted at MICCAI 2024", "", "2024-06-01", "2025-01-01", "", None, None),
        ("Accepted at NeurIPS 2025 (Spotlight)", "", "2025-09-20", "2025-10-01", "", "NeurIPS", 2025),
        ("Accepted as a short paper at MIDL 2025", "", "2025-04-01", "2025-05-01", "", None, None),
        ("Accepted for publication in IEEE Journal of Biomedical and Health Informatics (JBHI)", "", "2025-11-01", "2026-12-25", "", "IEEE JBHI", 2026),
        ("Published in Nature Methods", "Nature Methods (2025)", "2024-09-01", "2025-03-16", "", "Nature Methods", 2025),
    ]
    fails = 0
    for idx, (co, jr, pub, upd, doi, ev, ey) in enumerate(cases):
        got = parse_venue_and_year(co, jr, pub, upd, doi)
        gv, gy = (got[0], got[1]) if got else (None, None)
        if (gv, gy) != (ev, ey):
            fails += 1
            print(f"FAIL case {idx}: expected=({ev}, {ey}) got=({gv}, {gy}) | CO={co!r} JR={jr!r}")
    print(f"Selftest completed: {len(cases) - fails}/{len(cases)} passed.")
    if fails:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description="arXiv 2025-2026 BME Harvester")
    ap.add_argument("--selftest", action="store_true", help="Run venue/year parser unit tests and exit")
    ap.add_argument("--resume-cands", action="store_true", help="Skip arXiv API discovery and verify existing worker_arxiv_candidates.jsonl")
    ap.add_argument("--queries", type=str, default="", help="Comma-separated subset of query names to run")
    ap.add_argument("--round2-sparse", action="store_true", help="Run only Round-2 sparse-theme booster queries")
    ap.add_argument("--workers", type=int, default=16, help="Verification thread count (default: 16)")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return

    t0 = time.monotonic()
    log("=== Starting Subagent 2: arXiv 2025-2026 BME Harvester ===")

    if args.resume_cands and CANDS_PATH.exists():
        cands = [json.loads(ln) for ln in CANDS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
        dstats = {"resumed_from_file": str(CANDS_PATH), "matched_candidates": len(cands)}
        log(f"[RESUME] Loaded {len(cands)} candidates from {CANDS_PATH}")
    else:
        if args.round2_sparse:
            sel = ROUND2_QUERY_NAMES
        else:
            sel = [q.strip() for q in args.queries.split(",") if q.strip()] if args.queries else None
        cands, dstats = discover_candidates(selected_queries=sel)

    write_summary(dstats, {"status": "verifying", "verified_new": 0}, time.monotonic() - t0, status="verifying")
    vstats = verify_candidates(cands, max_workers=args.workers, discover_stats=dstats, t0=t0)
    elapsed = time.monotonic() - t0
    write_summary(dstats, vstats, elapsed, status="completed")
    log(
        f"=== FINISHED in {elapsed:.1f}s | verified_new={vstats['verified_new']} "
        f"| by_year={vstats['by_year']} | by_tier={vstats['by_tier']} ==="
    )


if __name__ == "__main__":
    main()
