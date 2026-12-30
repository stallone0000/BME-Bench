#!/usr/bin/env python3
"""Subagent 3: bioRxiv/medRxiv & Europe PMC 2025-2026 Top-Venue BME Harvester.

Two complementary free, unlimited official biomedical APIs:
  - Strategy A: Europe PMC REST API full-text ("github.com" OR "gitlab.com") search
    across all 36 Tier 1 & Tier 2 BME journals, resolved to 200-OK %PDF- via:
      (1) bioRxiv/medRxiv 2025-2026 published-papers index + direct /pubs/{srv}/{doi}
      (2) OpenAlex batch DOI lookup (50 DOIs/call -> arXiv, medRxiv/bioRxiv early CDN,
          IOPscience, Zenodo, university OA repositories)
      (3) Europe PMC fullTextUrlList direct non-blocked OA PDFs
      (4) arXiv exact-title fallback for high-value BME engineering/imaging journals
      + on-demand Europe PMC fullTextXML GitHub/GitLab hint extraction when a preprint
        PDF predates the published Code Availability URL.
  - Strategy B: Direct bioRxiv & medRxiv published-papers date sweep
    (2025-01-01 to 2026-12-30) filtered to exact canonical core.VENUE_TIERS journals,
    strict pub_year in (2025, 2026), BME + computational relevance filters, and
    10-theme round-robin balancing across all IEEE EMBC themes.

Strictly imports bme_harvest_core (never modifies it) and registers verified seeds
atomically via core.verify_and_store_seed().
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime as dt
import html
import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, "/data/shared/benchmarks/bme-bench/scripts")
import bme_harvest_core as core  # noqa: E402

LOG_PATH = core.LOGS_DIR / "worker_biorxiv.log"
SUMMARY_PATH = core.LOGS_DIR / "worker_biorxiv_summary.json"
META_CACHE_PATH = core.LOGS_DIR / "worker_biorxiv_meta_cache.json"

UA = core.UA
OA_UA = core.OA_HEADERS["User-Agent"]

# ---------------------------------------------------------------------------
# 1. Exact Canonical Venue Mapping (ALL target values MUST be in core.VENUE_TIERS)
# ---------------------------------------------------------------------------

# Europe PMC journal queries: (epmc_journal_query_name, canonical_venue, use_oa_only, max_epmc_records, wave_priority)
# wave_priority: 1 = core non-genomics BME engineering/imaging/neural/clinical (ALL hits, no OPEN_ACCESS:Y restriction)
#                2 = flagship CNS / methods / computational bio (capped reasonably on mega-broad journals)
EPMC_JOURNALS: list[tuple[str, str, bool, int, int]] = [
    # --- Wave 1: Core BME Engineering, Imaging, Neural, Signal, Optics, Biomechanics, Clinical ---
    ("Nat Biomed Eng", "Nature Biomedical Engineering", False, 500, 1),
    ("Sci Transl Med", "Science Translational Medicine", False, 500, 1),
    ("Sci Robot", "Science Robotics", False, 300, 1),
    ("Nat Photonics", "Nature Photonics", False, 300, 1),
    ("Nat Mach Intell", "Nature Machine Intelligence", False, 500, 1),
    ("Nat Comput Sci", "Nature Computational Science", False, 500, 1),
    ("IEEE Trans Med Imaging", "IEEE TMI", False, 600, 1),
    ("Med Image Anal", "Medical Image Analysis", False, 600, 1),
    ("Magn Reson Med", "Magnetic Resonance in Medicine", False, 500, 1),
    ("IEEE Trans Biomed Eng", "IEEE TBME", False, 400, 1),
    ("IEEE Trans Neural Syst Rehabil Eng", "IEEE TNSRE", False, 400, 1),
    ("IEEE J Biomed Health Inform", "IEEE JBHI", False, 400, 1),
    ("J Neural Eng", "Journal of Neural Engineering", False, 400, 1),
    ("Biomed Opt Express", "Biomedical Optics Express", False, 400, 1),
    ("Optica", "Optica", False, 300, 1),
    ("Light Sci Appl", "Light: Science & Applications", False, 300, 1),
    ("Med Phys", "Medical Physics", False, 500, 1),
    ("Phys Med Biol", "Physics in Medicine & Biology", False, 400, 1),
    ("Ann Biomed Eng", "Annals of Biomedical Engineering", False, 400, 1),
    ("J Biomech", "Journal of Biomechanics", False, 300, 1),
    ("Biomech Model Mechanobiol", "Biomechanics and Modeling in Mechanobiology", False, 300, 1),
    ("J Am Med Inform Assoc", "JAMIA", False, 400, 1),
    ("NPJ Digit Med", "npj Digital Medicine", True, 900, 1),
    ("Nat Med", "Nature Medicine", True, 500, 1),
    # --- Wave 2: Flagship CNS, Broad CNS, Methods & Computational Biology ---
    ("Nat Methods", "Nature Methods", False, 600, 2),
    ("Nat Biotechnol", "Nature Biotechnology", False, 400, 2),
    ("Nature", "Nature", True, 900, 2),
    ("Science", "Science", False, 400, 2),
    ("Cell", "Cell", False, 400, 2),
    ("Cell Syst", "Cell Systems", False, 300, 2),
    ("Genome Res", "Genome Research", True, 400, 2),
    ("Sci Adv", "Science Advances", True, 1100, 2),
    ("Proc Natl Acad Sci U S A", "PNAS", True, 1200, 2),
    ("Nat Commun", "Nature Communications", True, 1600, 2),
    ("Bioinformatics", "Bioinformatics", True, 500, 2),
    ("Nucleic Acids Res", "Nucleic Acids Research", True, 350, 2),
]

# Exact normalized (lowercase, whitespace/punct normalized) published_journal -> canonical core.VENUE_TIERS key
def _norm_jkey(name: str) -> str:
    s = html.unescape(name or "").strip().lower()
    s = s.replace("&amp;", "&").replace(" and ", " & ")
    s = re.sub(r"[^a-z0-9&]+", " ", s).strip()
    return s


RAW_JOURNAL_ALIASES: dict[str, str] = {
    # Tier 1 CNS
    "Nature": "Nature",
    "Science": "Science",
    "Cell": "Cell",
    "Nature Biomedical Engineering": "Nature Biomedical Engineering",
    "Nat Biomed Eng": "Nature Biomedical Engineering",
    "Nature Methods": "Nature Methods",
    "Nat Methods": "Nature Methods",
    "Nature Biotechnology": "Nature Biotechnology",
    "Nat Biotechnol": "Nature Biotechnology",
    "Nature Machine Intelligence": "Nature Machine Intelligence",
    "Nat Mach Intell": "Nature Machine Intelligence",
    "Nature Computational Science": "Nature Computational Science",
    "Nat Comput Sci": "Nature Computational Science",
    "Nature Photonics": "Nature Photonics",
    "Nat Photonics": "Nature Photonics",
    "Nature Medicine": "Nature Medicine",
    "Nat Med": "Nature Medicine",
    "Science Robotics": "Science Robotics",
    "Sci Robot": "Science Robotics",
    "Science Translational Medicine": "Science Translational Medicine",
    "Sci Transl Med": "Science Translational Medicine",
    "Nature Communications": "Nature Communications",
    "Nat Commun": "Nature Communications",
    "Science Advances": "Science Advances",
    "Sci Adv": "Science Advances",
    "PNAS": "PNAS",
    "Proceedings of the National Academy of Sciences": "PNAS",
    "Proceedings of the National Academy of Sciences of the United States of America": "PNAS",
    "Proc Natl Acad Sci U S A": "PNAS",
    # Tier 2 BME Journals
    "IEEE Transactions on Medical Imaging": "IEEE TMI",
    "IEEE Trans Med Imaging": "IEEE TMI",
    "IEEE TMI": "IEEE TMI",
    "Medical Image Analysis": "Medical Image Analysis",
    "Med Image Anal": "Medical Image Analysis",
    "Magnetic Resonance in Medicine": "Magnetic Resonance in Medicine",
    "Magn Reson Med": "Magnetic Resonance in Medicine",
    "Optica": "Optica",
    "Light: Science & Applications": "Light: Science & Applications",
    "Light: Science and Applications": "Light: Science & Applications",
    "Light, Science & Applications": "Light: Science & Applications",
    "Light Sci Appl": "Light: Science & Applications",
    "Biomedical Optics Express": "Biomedical Optics Express",
    "Biomed Opt Express": "Biomedical Optics Express",
    "IEEE Transactions on Biomedical Engineering": "IEEE TBME",
    "IEEE Trans Biomed Eng": "IEEE TBME",
    "IEEE TBME": "IEEE TBME",
    "IEEE Transactions on Neural Systems and Rehabilitation Engineering": "IEEE TNSRE",
    "IEEE Trans Neural Syst Rehabil Eng": "IEEE TNSRE",
    "IEEE TNSRE": "IEEE TNSRE",
    "IEEE Journal of Biomedical and Health Informatics": "IEEE JBHI",
    "IEEE J Biomed Health Inform": "IEEE JBHI",
    "IEEE JBHI": "IEEE JBHI",
    "Journal of Neural Engineering": "Journal of Neural Engineering",
    "J Neural Eng": "Journal of Neural Engineering",
    "Journal of the American Medical Informatics Association": "JAMIA",
    "J Am Med Inform Assoc": "JAMIA",
    "JAMIA": "JAMIA",
    "npj Digital Medicine": "npj Digital Medicine",
    "NPJ Digital Medicine": "npj Digital Medicine",
    "NPJ Digit Med": "npj Digital Medicine",
    "Computer Methods in Applied Mechanics and Engineering": "CMAME",
    "CMAME": "CMAME",
    "Biomechanics and Modeling in Mechanobiology": "Biomechanics and Modeling in Mechanobiology",
    "Biomech Model Mechanobiol": "Biomechanics and Modeling in Mechanobiology",
    "Journal of Biomechanics": "Journal of Biomechanics",
    "J Biomech": "Journal of Biomechanics",
    "Medical Physics": "Medical Physics",
    "Med Phys": "Medical Physics",
    "Physics in Medicine & Biology": "Physics in Medicine & Biology",
    "Physics in Medicine and Biology": "Physics in Medicine & Biology",
    "Phys Med Biol": "Physics in Medicine & Biology",
    "Annals of Biomedical Engineering": "Annals of Biomedical Engineering",
    "Ann Biomed Eng": "Annals of Biomedical Engineering",
    "IEEE Transactions on Robotics": "IEEE T-RO",
    "IEEE T-RO": "IEEE T-RO",
    "The International Journal of Robotics Research": "IJRR",
    "International Journal of Robotics Research": "IJRR",
    "IJRR": "IJRR",
    "IEEE Transactions on Medical Robotics and Bionics": "IEEE TMRB",
    "IEEE TMRB": "IEEE TMRB",
    "Bioinformatics": "Bioinformatics",
    "Genome Research": "Genome Research",
    "Genome Res": "Genome Research",
    "Cell Systems": "Cell Systems",
    "Cell Syst": "Cell Systems",
    "Nucleic Acids Research": "Nucleic Acids Research",
    "Nucleic Acids Res": "Nucleic Acids Research",
    "IEEE/ACM Transactions on Computational Biology and Bioinformatics": "IEEE/ACM TCBB",
    "IEEE ACM Transactions on Computational Biology and Bioinformatics": "IEEE/ACM TCBB",
    "IEEE/ACM TCBB": "IEEE/ACM TCBB",
}

JOURNAL_MAP: dict[str, str] = {}
for k, v in RAW_JOURNAL_ALIASES.items():
    assert v in core.VENUE_TIERS, f"Invalid venue mapping target: {v}"
    JOURNAL_MAP[_norm_jkey(k)] = v

# Sanity check all EPMC journal canonical targets
for _, _cv, _, _, _ in EPMC_JOURNALS:
    assert _cv in core.VENUE_TIERS, f"Invalid EPMC canonical venue: {_cv}"


def map_journal_to_canonical(journal_name: str) -> str:
    return JOURNAL_MAP.get(_norm_jkey(journal_name), "")


# ---------------------------------------------------------------------------
# 2. Domain / Computational Filters & Theme Classifier for Round-Robin Balance
# ---------------------------------------------------------------------------

BROAD_CNS_VENUES = {
    "Nature",
    "Science",
    "Cell",
    "Nature Communications",
    "Science Advances",
    "PNAS",
}

T05_HEAVY_VENUES = {
    "Bioinformatics",
    "Nucleic Acids Research",
    "Genome Research",
    "Cell Systems",
    "IEEE/ACM TCBB",
}

GITHUB_URL_RE = re.compile(
    r"(?:https?://(?:www\.)?)?(github\.com|gitlab\.com)/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)",
    re.I,
)

# Computational / algorithmic / software / biomedical engineering signal for Strategy B filtering
COMP_SIGNAL_RE = re.compile(
    r"\b(github|gitlab|open[- ]source|source\s+code|code\s+availability|freely\s+available|publicly\s+available|"
    r"software|package|toolbox|toolkit|pipeline|framework|algorithm|computational|python|pytorch|tensorflow|matlab|"
    r"deep\s+learning|machine\s+learning|neural\s+network|foundation\s+model|transformer|diffusion\s+model|"
    r"large\s+language\s+model|multimodal|self[- ]supervised|contrastive\s+learning|graph\s+neural|reinforcement\s+learning|"
    r"segmentation|reconstruction|registration|super[- ]resolution|denoising|deconvolution|beamforming|"
    r"decoding|spike\s+sorting|signal\s+processing|time[- ]series|forecasting|classification|prediction\s+model|"
    r"finite\s+element|computational\s+fluid|cfd\b|biomechanical\s+model|musculoskeletal\s+model|in\s+silico|"
    r"simulation|simulator|digital\s+twin|dosimetry|treatment\s+planning|closed[- ]loop|control\s+system|controller|"
    r"benchmark|web\s+server|cli\b|library|repository)\b",
    re.I,
)

# Non-genomics BME engineering signal (prioritized ahead of pure genomics in broad venues!)
NON_GENOMICS_BME_RE = re.compile(
    r"\b(mri\b|fmri\b|dmri\b|k-space|computed\s+tomography|cbct|pet\b|spect\b|ultrasound|echocardiogra|elastogra|"
    r"photoacoustic|optoacoustic|optical\s+coherence\s+tomography|\boct\b|microscop|super[- ]resolution|light[- ]sheet|histopatholog|whole[- ]slide|\bwsi\b|radiolog|radiomic|"
    r"electrocardiogra|\becg\b|\bekg\b|photoplethysmogra|\bppg\b|rppg|electroencephalogra|\beeg\b|ecog\b|seeg\b|meg\b|electromyogra|\bemg\b|polysomnogra|"
    r"brain[- ]computer\s+interface|\bbci\b|neural\s+decod|spike\s+sort|neuropixels|deep\s+brain\s+stimulat|\bdbs\b|\btms\b|cochlear|retinal\s+implant|neuroprosthe|"
    r"cardiovascular|hemodynamic|blood\s+flow|coronary|aortic|myocardi|arrhythmi|cardiac|atrial|ventricul|respirat|ventilat|spirometr|pulmonary|"
    r"biomechanic|musculoskeletal|exoskeleton|prosthe|orthotic|gait|rehabilitat|surgical\s+robot|laparoscop|endoscop|catheter|needle\s+steer|soft\s+tissue|"
    r"radiotherap|dosimetr|imrt|vmat|proton\s+therapy|ablation|artificial\s+pancreas|insulin|glucose|anesthesia|sepsis|icu\b|intensive\s+care|"
    r"wearable|smartwatch|blood\s+pressure|spo2|sleep\s+apnea|electronic\s+health\s+record|\behr\b|clinical\s+decision|triage|prognos|diagnos)\b",
    re.I,
)

# Lightweight theme hint rules (used ONLY for hint_theme metadata & round-robin theme balancing!)
THEME_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("T09_BRB", re.compile(r"\b(exoskeleton|prosthe|orthotic|surgical\s+robot|continuum\s+robot|catheter\s+steer|laparoscop|endoscop|biomechanic|musculoskeletal|gait\b|kinematic|soft\s+tissue\s+deform|finite\s+element|tendon[- ]driven|haptic|assistive\s+robot|da\s+vinci|dvrk)\b", re.I)),
    ("T07_NRE", re.compile(r"\b(brain[- ]computer\s+interface|\bbci\b|neural\s+decod|spike\s+sort|neuropixels|ecog\b|seeg\b|deep\s+brain\s+stimulat|\bdbs\b|\btms\b|\btdcs\b|neuromodulat|neuroprosthe|cochlear|retinal\s+implant|rehabilitat|motor\s+imagery|intracortical|calcium\s+imaging)\b", re.I)),
    ("T08_BSWS", re.compile(r"\b(wearable|smartwatch|wristband|smart\s+ring|inertial\s+measurement|\bimu\b|ubiquitous|body\s+sensor|ambulatory|human[- ]machine\s+interface|tactile\s+sensor|flexible\s+sensor|epidermal|patch\s+sensor|rppg|cuffless\s+blood\s+pressure)\b", re.I)),
    ("T06_CPS", re.compile(r"\b(hemodynamic|cardiovascular|blood\s+flow|coronary|aortic|ffr\b|myocardi|ventricul|atrial\s+fibrillat|arrhythmi|cardiac\s+mechanics|echocardiogra|respirat|ventilat|spirometr|pulmonary|lung\s+mechanics|sleep\s+apnea|arterial\s+pressure|heart\s+failure)\b", re.I)),
    ("T10_TDST", re.compile(r"\b(radiotherap|dosimetr|imrt|vmat|brachytherap|proton\s+therapy|dose\s+calculation|dose\s+prediction|treatment\s+planning|ablation|hifu|drug\s+delivery|artificial\s+pancreas|insulin\s+dosing|glycemic\s+control|anesthesia\s+control|photodynamic|therapeutic\s+ultrasound|point[- ]of[- ]care|biosensor)\b", re.I)),
    ("T02_BIIP_TECH", re.compile(r"\b(k-space|mri\s+recon|ct\s+recon|cbct\s+recon|pet\s+recon|ultrasound\s+beamform|photoacoustic|optoacoustic|optical\s+coherence\s+tomography|\boct\b|super[- ]resolution\s+microscop|smlm|light[- ]sheet|multiphoton|two[- ]photon|endomicroscop|fluorescence\s+lifetime|speckle|elastograph|pulse\s+sequence|rf\s+coil|tomographic\s+recon)\b", re.I)),
    ("T01_BSP", re.compile(r"\b(electrocardiogra|\becg\b|\bekg\b|photoplethysmogra|\bppg\b|electroencephalogra|\beeg\b|electromyogra|\bemg\b|semg\b|magnetoencephalogra|\bmeg\b|polysomnogra|\bpsg\b|phonocardiogra|\bpcg\b|heart\s+rate\s+variability|artifact\s+removal|signal\s+denoising|biomedical\s+signal)\b", re.I)),
    ("T03_MIC", re.compile(r"\b(medical\s+image|radiolog|histopatholog|whole[- ]slide|\bwsi\b|pathology|mri\b|fmri\b|dmri\b|ct\s+scan|computed\s+tomography|segmentation|image\s+registration|lesion\s+detect|tumor\s+segment|radiomic|dicom|nifti|fundus|retinal\s+image|chest\s+x[- ]ray|mammogra|dermoscopy)\b", re.I)),
    ("T11_BHI", re.compile(r"\b(electronic\s+health\s+record|\behr\b|clinical\s+decision|clinical\s+note|clinical\s+nlp|medical\s+llm|icu\b|intensive\s+care|sepsis\s+predict|mortality\s+predict|readmission|hospital|triage|fhir|hl7|health\s+informatics|clinical\s+trial|pharmacovigilance|diagnosis\s+support|prognostic\s+model|digital\s+health)\b", re.I)),
    ("T05_CSB", re.compile(r"\b(single[- ]cell|scrna|spatial\s+transcriptom|multi[- ]omics|genomic|sequenc|nanopore|variant\s+call|basecall|metagenom|proteom|protein\s+design|protein\s+structure|rna\s+design|antibody|gene\s+regulatory|phylogenet|molecular\s+dynamics|systems\s+biology|synthetic\s+biology|cell\s+segment|cell\s+track)\b", re.I)),
]

VENUE_DEFAULT_THEME: dict[str, str] = {
    "IEEE TMI": "T03_MIC",
    "Medical Image Analysis": "T03_MIC",
    "Magnetic Resonance in Medicine": "T02_BIIP_TECH",
    "Biomedical Optics Express": "T02_BIIP_TECH",
    "Optica": "T02_BIIP_TECH",
    "Light: Science & Applications": "T02_BIIP_TECH",
    "Nature Photonics": "T02_BIIP_TECH",
    "Journal of Neural Engineering": "T07_NRE",
    "IEEE TNSRE": "T07_NRE",
    "IEEE TBME": "T01_BSP",
    "IEEE JBHI": "T11_BHI",
    "JAMIA": "T11_BHI",
    "npj Digital Medicine": "T11_BHI",
    "Medical Physics": "T10_TDST",
    "Physics in Medicine & Biology": "T10_TDST",
    "Journal of Biomechanics": "T09_BRB",
    "Biomechanics and Modeling in Mechanobiology": "T09_BRB",
    "Science Robotics": "T09_BRB",
    "IEEE T-RO": "T09_BRB",
    "IJRR": "T09_BRB",
    "IEEE TMRB": "T09_BRB",
    "Annals of Biomedical Engineering": "T06_CPS",
    "Bioinformatics": "T05_CSB",
    "Genome Research": "T05_CSB",
    "Cell Systems": "T05_CSB",
    "Nucleic Acids Research": "T05_CSB",
    "IEEE/ACM TCBB": "T05_CSB",
}


def infer_hint_theme(venue: str, title: str, abstract: str = "") -> str:
    blob = f"{title} {abstract[:1500]}"
    for theme, rx in THEME_RULES:
        if rx.search(blob):
            return theme
    return VENUE_DEFAULT_THEME.get(venue, "T05_CSB")


def extract_github_hints_from_text(text: str) -> list[str]:
    if not text:
        return []
    seen: list[str] = []
    seen_set: set[str] = set()
    for m in GITHUB_URL_RE.finditer(text):
        nr = core.norm_repo(f"https://{m.group(1)}/{m.group(2)}/{m.group(3)}")
        if nr and nr not in seen_set:
            owner = nr.split("/")[3]
            owner_repo = "/".join(nr.split("/")[3:5])
            if owner not in core.BLOCKED_OWNERS and owner_repo not in core.BLOCKED_REPOS:
                seen_set.add(nr)
                seen.append(nr)
    return seen[:6]


# ---------------------------------------------------------------------------
# 3. Logging & Rate-Limited HTTP Utilities
# ---------------------------------------------------------------------------

_log_lock = threading.Lock()


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    with _log_lock:
        print(line, flush=True)
        try:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a") as f:
                f.write(line + "\n")
        except Exception:
            pass


class HostThrottle:
    """Polite per-host minimum-interval rate limiter with dynamic 429 backoff."""

    def __init__(self, host_intervals: dict[str, float]):
        self._intervals = dict(host_intervals)
        self._locks: dict[str, threading.Lock] = {}
        self._next_ok: dict[str, float] = {}
        self._meta_lock = threading.Lock()

    def _get_lock(self, host: str) -> threading.Lock:
        with self._meta_lock:
            if host not in self._locks:
                self._locks[host] = threading.Lock()
            return self._locks[host]

    def wait(self, host: str) -> None:
        interval = self._intervals.get(host, 0.0)
        if interval <= 0.0:
            return
        lk = self._get_lock(host)
        with lk:
            now = time.monotonic()
            nxt = self._next_ok.get(host, 0.0)
            if nxt > now:
                time.sleep(nxt - now)
            self._next_ok[host] = time.monotonic() + interval

    def penalize(self, host: str, extra_sec: float = 4.0) -> None:
        lk = self._get_lock(host)
        with lk:
            now = time.monotonic()
            cur = self._next_ok.get(host, now)
            self._next_ok[host] = max(cur, now) + extra_sec


THROTTLE = HostThrottle({
    "www.biorxiv.org": 0.55,        # Polite spacing so bioRxiv CDN stays 200 OK (auto-backs off on 429)
    "www.medrxiv.org": 0.10,        # medRxiv CDN is fast & reliable
    "api.biorxiv.org": 0.12,        # bioRxiv/medRxiv API
    "arxiv.org": 0.15,              # arXiv PDF
    "api.unpaywall.org": 0.04,      # Unpaywall 100k/day free OA API
    "www.ebi.ac.uk": 0.22,          # Europe PMC REST API
    "iopscience.iop.org": 0.22,     # IOPscience OA PDFs
})


def http_get_bytes(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: int = 22,
    max_bytes: int = 35 * 1024 * 1024,
    retries: int = 3,
) -> tuple[int, bytes | None]:
    host = urllib.parse.urlparse(url).netloc.lower()
    hdrs = headers or {"User-Agent": OA_UA}
    last_code = 0
    for attempt in range(retries):
        THROTTLE.wait(host)
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read(max_bytes)
        except urllib.error.HTTPError as e:
            last_code = e.code
            if e.code == 429:
                THROTTLE.penalize(host, extra_sec=3.0 + 2.0 * attempt)
                time.sleep(1.5 * (attempt + 1))
                continue
            if e.code in (500, 502, 503, 504):
                time.sleep(1.2 * (attempt + 1))
                continue
            return e.code, None
        except Exception:
            last_code = -1
            if attempt + 1 < retries:
                time.sleep(0.8 * (attempt + 1))
    return last_code, None


def http_get_json(url: str, headers: dict[str, str] | None = None, timeout: int = 24, retries: int = 4) -> dict | list | None:
    code, data = http_get_bytes(url, headers=headers, timeout=timeout, max_bytes=12 * 1024 * 1024, retries=retries)
    if code != 200 or not data:
        return None
    try:
        return json.loads(data.decode("utf-8", errors="ignore"))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 4. PDF URL Filtering, Ranking & Downloading
# ---------------------------------------------------------------------------

BLOCKED_PDF_HOST_SUBSTRS = (
    "europepmc.org",
    "pmc.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov/pmc",
    "www.nature.com/articles/",
    "nature.com/articles/",
    "onlinelibrary.wiley.com",
    "academic.oup.com",
    "www.sciencedirect.com",
    "sciencedirect.com",
    "linkinghub.elsevier.com",
    "genome.cshlp.org",
    "ieeexplore.ieee.org",
    "www.science.org",
    "science.org/doi/",
    "www.pnas.org",
    "pnas.org/doi/",
    "www.cell.com",
    "cell.com/",
    "link.springer.com",
    "media.springernature.com",
    "journals.sagepub.com",
    "tandfonline.com",
    "liebertpub.com",
    "ahajournals.org",
    "jci.org",
    "jamanetwork.com",
    "nejm.org",
    "thelancet.com",
    "bmj.com",
    "opg.optica.org",
)


def is_blocked_pdf_url(url: str) -> bool:
    if not url or not url.startswith("http"):
        return True
    low = url.lower()
    if any(b in low for b in BLOCKED_PDF_HOST_SUBSTRS):
        return True
    # bioRxiv/medRxiv non-early redirect paths (/content/10.1101/...) often 403/timeout;
    # prefer /content/{server}/early/YYYY/MM/DD/...full.pdf instead!
    if ("biorxiv.org/content/10.1101/" in low or "medrxiv.org/content/10.1101/" in low):
        return True
    return False


def pdf_url_priority(url: str) -> tuple[int, str]:
    low = url.lower()
    # Prefer newer early/YYYY/MM/DD/ date (reverse lexicographical via negated digits)
    m_dt = re.search(r"/early/(\d{4})/(\d{2})/(\d{2})/", low)
    inv_dt = "".join(str(9 - int(ch)) for ch in (m_dt.group(1) + m_dt.group(2) + m_dt.group(3))) if m_dt else "99999999"
    if "arxiv.org/pdf/" in low or "arxiv.org/abs/" in low:
        return (10, inv_dt)  # Instant, zero 403/429
    if "medrxiv.org/content/medrxiv/early/" in low:
        return (20, inv_dt)  # 100% 200 OK, newest version first
    if "iopscience.iop.org/article/" in low:
        return (25, inv_dt)  # 100% 200 OK for J Neural Eng & PMB
    if "zenodo.org/" in low:
        return (30, inv_dt)
    if "biorxiv.org/content/biorxiv/early/" in low:
        return (45, inv_dt)  # Works great with polite throttle, newest version first
    # University institutional repos (pure.*, ora.ox.ac.uk, repository.*, hal.science, etc.)
    return (35, inv_dt)


def build_early_preprint_pdf(server: str, preprint_doi: str, preprint_date: str) -> str:
    """Build direct CDN PDF URL: https://www.{srv}.org/content/{srv}/early/YYYY/MM/DD/{suffix}.full.pdf"""
    if not server or not preprint_doi or not preprint_date or "/" not in preprint_doi:
        return ""
    srv = server.lower().strip()
    if srv not in ("biorxiv", "medrxiv"):
        return ""
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", preprint_date.strip())
    if not m:
        return ""
    suf = preprint_doi.split("/", 1)[1].strip()
    return f"https://www.{srv}.org/content/{srv}/early/{m.group(1)}/{m.group(2)}/{m.group(3)}/{suf}.full.pdf"


def resolve_latest_biorxiv_early_pdf(server: str, preprint_doi: str) -> str:
    """Query api.biorxiv.org/details/{srv}/{preprint_doi} for the latest version's exact early CDN PDF URL."""
    srv = server.lower().strip()
    if srv not in ("biorxiv", "medrxiv") or not preprint_doi:
        return ""
    d = http_get_json(f"https://api.biorxiv.org/details/{srv}/{preprint_doi}", timeout=14, retries=2)
    if not isinstance(d, dict):
        return ""
    coll = d.get("collection") or []
    if not coll:
        return ""
    latest = coll[-1]
    dt_str = str(latest.get("date") or "")
    return build_early_preprint_pdf(srv, preprint_doi, dt_str)


def download_pdf_polite(url: str, dest: Path, timeout: int = 26) -> tuple[bool, int]:
    """Rate-limited PDF download returning (ok, http_code) with strict %PDF- check."""
    url = core.normalize_pdf_url(url)
    if not url or not url.startswith("http"):
        return False, 0
    host = urllib.parse.urlparse(url).netloc.lower()
    tmp = dest.with_suffix(".pdf.part")
    for attempt in range(2):
        THROTTLE.wait(host)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/pdf,*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read(35 * 1024 * 1024)
            if b"%PDF-" not in data[:128] or len(data) < 25000:
                return False, 200
            tmp.write_bytes(data)
            tmp.replace(dest)
            return True, 200
        except urllib.error.HTTPError as e:
            if e.code == 429:
                THROTTLE.penalize(host, extra_sec=4.0 + 3.0 * attempt)
                if attempt == 0:
                    time.sleep(2.5)
                    continue
            return False, e.code
        except Exception:
            if attempt == 0 and host in ("www.biorxiv.org", "www.medrxiv.org", "arxiv.org"):
                time.sleep(1.0)
                continue
            return False, -1
        finally:
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
    return False, -1


# ---------------------------------------------------------------------------
# 5. Phase 0: bioRxiv & medRxiv 2025-2026 Published-Papers Date Sweep
# ---------------------------------------------------------------------------

def make_date_chunks(start_date: dt.date, end_date: dt.date, step_days: int) -> list[tuple[str, str]]:
    chunks: list[tuple[str, str]] = []
    cur = start_date
    while cur <= end_date:
        nxt = min(end_date, cur + dt.timedelta(days=step_days - 1))
        chunks.append((cur.isoformat(), nxt.isoformat()))
        cur = nxt + dt.timedelta(days=1)
    return chunks


def fetch_biorxiv_pubs_chunk(server: str, start_s: str, end_s: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cursor = 0
    total = None
    while True:
        url = f"https://api.biorxiv.org/pubs/{server}/{start_s}/{end_s}/{cursor}"
        d = http_get_json(url, timeout=26, retries=4)
        if not isinstance(d, dict):
            break
        msgs = d.get("messages") or []
        if msgs and isinstance(msgs[0], dict):
            status = str(msgs[0].get("status", ""))
            if "no posts" in status.lower():
                break
            if total is None:
                try:
                    total = int(msgs[0].get("total", 0))
                except Exception:
                    total = 0
        coll = d.get("collection") or []
        if not coll:
            break
        out.extend(coll)
        cursor += len(coll)
        if total is not None and cursor >= total:
            break
        if len(coll) < 100:
            break
    return out


def sweep_biorxiv_medrxiv_2025_2026(max_meta_workers: int = 8) -> tuple[dict[str, dict[str, str]], list[dict[str, Any]], dict[str, int]]:
    """Sweep ALL published bioRxiv & medRxiv papers in 2025-01-01..2026-12-30.

    Returns:
      - preprint_by_pub_doi: pub_doi.lower() -> {server, preprint_doi, preprint_date, preprint_abstract}
      - strategy_b_cands: filtered candidates matching exact core.VENUE_TIERS & strict 2025/2026
      - stats: telemetry counters
    """
    t0 = time.time()
    med_chunks = make_date_chunks(dt.date(2025, 1, 1), dt.date(2026, 12, 30), step_days=31)
    bio_chunks = make_date_chunks(dt.date(2025, 1, 1), dt.date(2026, 12, 30), step_days=16)
    jobs: list[tuple[str, str, str]] = [("medrxiv", s, e) for s, e in med_chunks] + [("biorxiv", s, e) for s, e in bio_chunks]
    log(f"[Phase 0] Sweeping bioRxiv ({len(bio_chunks)} chunks) + medRxiv ({len(med_chunks)} chunks) pubs for 2025-2026...")

    preprint_by_pub_doi: dict[str, dict[str, str]] = {}
    strategy_b_raw: list[dict[str, Any]] = []
    seen_b_keys: set[str] = set()
    stats = collections.Counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_meta_workers) as ex:
        futs = {ex.submit(fetch_biorxiv_pubs_chunk, srv, s, e): (srv, s, e) for srv, s, e in jobs}
        done_cnt = 0
        for fut in concurrent.futures.as_completed(futs):
            srv, s, e = futs[fut]
            done_cnt += 1
            try:
                rows = fut.result()
            except Exception:
                rows = []
            stats[f"{srv}_raw_rows"] += len(rows)
            for r in rows:
                pub_date = str(r.get("published_date") or "").strip()
                if not (pub_date.startswith("2025-") or pub_date.startswith("2026-")):
                    continue
                pub_year = int(pub_date[:4])
                if pub_year not in (2025, 2026):
                    continue

                pub_doi = str(r.get("published_doi") or "").strip().lower()
                pdoi = str(r.get("preprint_doi") or "").strip()
                pdate = str(r.get("preprint_date") or "").strip()
                title = html.unescape(str(r.get("preprint_title") or "")).strip()
                abstract = html.unescape(str(r.get("preprint_abstract") or "")).strip()
                pjournal = str(r.get("published_journal") or "").strip()

                if pub_doi and pdoi and pdate:
                    preprint_by_pub_doi[pub_doi] = {
                        "server": srv,
                        "preprint_doi": pdoi,
                        "preprint_date": pdate,
                        "preprint_abstract": abstract,
                    }

                venue = map_journal_to_canonical(pjournal)
                if not venue:
                    continue
                stats[f"{srv}_venue_matched"] += 1

                if not title or len(title) < 14 or core.REJECT_TITLE_RE.search(title):
                    continue

                dedup_k = pub_doi or core.norm_title(title)
                if dedup_k in seen_b_keys:
                    continue
                seen_b_keys.add(dedup_k)

                blob = f"{title} {abstract}"
                abs_gh = extract_github_hints_from_text(blob)
                has_bme = bool(core.BME_BROAD_FILTER_RE.search(blob))
                has_comp = bool(COMP_SIGNAL_RE.search(blob))
                has_non_genomics = bool(NON_GENOMICS_BME_RE.search(blob))

                # Broad venue filter: MUST match BME_BROAD_FILTER_RE, and for broad CNS also require computational/code signal!
                if venue not in core.PURE_BME_VENUES:
                    if not has_bme:
                        stats["stratB_filtered_non_bme"] += 1
                        continue
                    if venue in BROAD_CNS_VENUES and not (abs_gh or has_comp):
                        stats["stratB_filtered_wetlab"] += 1
                        continue
                else:
                    # Even for pure BME venues, skip pure wet-lab/clinical-trial-only papers with zero computational/code signal
                    # (unless they mention github/gitlab or are from inherently computational/imaging/signal/robotics venues)
                    if venue in ("Nature Medicine", "Science Translational Medicine", "Nature Biomedical Engineering", "Cell Systems", "Genome Research"):
                        if not (abs_gh or has_comp):
                            stats["stratB_filtered_wetlab_pure"] += 1
                            continue

                early_pdf = build_early_preprint_pdf(srv, pdoi, pdate)
                if not early_pdf:
                    continue

                theme = infer_hint_theme(venue, title, abstract)
                strategy_b_raw.append({
                    "strategy": f"B_{srv}",
                    "server": srv,
                    "title": title,
                    "venue": venue,
                    "pub_year": pub_year,
                    "published_date": pub_date,
                    "doi": pub_doi,
                    "preprint_doi": pdoi,
                    "preprint_date": pdate,
                    "abstract": abstract,
                    "pdf_urls": [early_pdf],
                    "hint_repos": abs_gh,
                    "hint_theme": theme,
                    "pmcid": "",
                    "has_abs_gh": bool(abs_gh),
                    "has_non_genomics": has_non_genomics,
                    "has_comp": has_comp,
                })
                stats[f"stratB_{srv}_kept"] += 1

            if done_cnt % 18 == 0 or done_cnt == len(jobs):
                log(
                    f"[Phase 0] Chunks {done_cnt}/{len(jobs)} | doi_index={len(preprint_by_pub_doi)} "
                    f"| stratB_kept={len(strategy_b_raw)} ({time.time() - t0:.1f}s)"
                )

    return preprint_by_pub_doi, strategy_b_raw, dict(stats)


# ---------------------------------------------------------------------------
# 6. Phase 1: Strategy A — Europe PMC Full-Text ("github.com" OR "gitlab.com")
# ---------------------------------------------------------------------------

def fetch_epmc_journal(
    epmc_j: str,
    canonical_venue: str,
    use_oa_only: bool,
    max_records: int,
) -> list[dict[str, Any]]:
    """Query Europe PMC separately for PUB_YEAR:2025 and PUB_YEAR:2026 so large journals
    stay evenly balanced across both 2025 and 2026, and each query is fast and reliable."""
    oa_clause = "OPEN_ACCESS:Y AND " if use_oa_only else ""
    results: list[dict[str, Any]] = []
    per_year_cap = max(100, (max_records + 1) // 2)

    for yr in (2025, 2026):
        query = f'{oa_clause}PUB_YEAR:{yr} AND ("github.com" OR "gitlab.com") AND JOURNAL:"{epmc_j}"'
        yr_rows: list[dict[str, Any]] = []
        cursor = "*"
        page_size = min(200, per_year_cap)

        while len(yr_rows) < per_year_cap:
            params = {
                "query": query,
                "format": "json",
                "resultType": "core",
                "pageSize": str(page_size),
                "cursorMark": cursor,
            }
            url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(params)
            d = http_get_json(url, timeout=26, retries=5)
            if not isinstance(d, dict):
                break
            batch = (d.get("resultList") or {}).get("result") or []
            if not batch:
                break
            yr_rows.extend(batch)
            nxt = d.get("nextCursorMark")
            if not nxt or nxt == cursor or len(batch) < page_size:
                break
            cursor = nxt
        results.extend(yr_rows[:per_year_cap])

    return results[:max_records]


def sweep_epmc_strategy_a(
    preprint_by_pub_doi: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    t0 = time.time()
    log(f"[Phase 1] Sweeping Europe PMC across {len(EPMC_JOURNALS)} Tier1/Tier2 journals...")
    cands: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    stats = collections.Counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {
            ex.submit(fetch_epmc_journal, ej, cv, oa_only, cap): (ej, cv, wave)
            for ej, cv, oa_only, cap, wave in EPMC_JOURNALS
        }
        for fut in concurrent.futures.as_completed(futs):
            ej, venue, wave = futs[fut]
            try:
                rows = fut.result()
            except Exception:
                rows = []
            stats["epmc_raw_rows"] += len(rows)
            kept_j = 0
            for r in rows:
                try:
                    pub_year = int(str(r.get("pubYear") or "0")[:4])
                except Exception:
                    continue
                if pub_year not in (2025, 2026):
                    continue

                title = html.unescape(str(r.get("title") or "")).strip().rstrip(".")
                if not title or len(title) < 14 or core.REJECT_TITLE_RE.search(title):
                    continue
                abstract = html.unescape(str(r.get("abstractText") or "")).strip()
                doi = str(r.get("doi") or "").strip().lower()
                pmcid = str(r.get("pmcid") or "").strip()

                # Strict broad-venue BME filter
                if venue not in core.PURE_BME_VENUES:
                    if not core.BME_BROAD_FILTER_RE.search(f"{title} {abstract}"):
                        stats["epmc_filtered_non_bme"] += 1
                        continue

                dedup_k = doi or core.norm_title(title)
                if dedup_k in seen_keys:
                    continue
                seen_keys.add(dedup_k)

                pdf_urls: list[str] = []
                server = ""
                preprint_doi = ""
                preprint_date = ""

                # 1) O(1) lookup against our complete 2025-2026 bioRxiv/medRxiv index!
                if doi and doi in preprint_by_pub_doi:
                    pinfo = preprint_by_pub_doi[doi]
                    server = pinfo["server"]
                    preprint_doi = pinfo["preprint_doi"]
                    preprint_date = pinfo["preprint_date"]
                    ep = build_early_preprint_pdf(server, preprint_doi, preprint_date)
                    if ep:
                        pdf_urls.append(ep)
                        stats["epmc_matched_local_preprint"] += 1

                # 2) Direct IOPscience OA PDF URL for J Neural Eng & Physics in Medicine & Biology (10.1088/...)
                if doi.startswith("10.1088/"):
                    pdf_urls.append(f"https://iopscience.iop.org/article/{doi}/pdf")

                # 3) Check fullTextUrlList for any direct non-blocked OA PDF URL
                for ft in (r.get("fullTextUrlList") or {}).get("fullTextUrl") or []:
                    if str(ft.get("documentStyle") or "").lower() == "pdf":
                        u = str(ft.get("url") or "").strip()
                        if u and not is_blocked_pdf_url(u) and u not in pdf_urls:
                            pdf_urls.append(u)

                abs_gh = extract_github_hints_from_text(f"{title} {abstract}")
                theme = infer_hint_theme(venue, title, abstract)
                cands.append({
                    "strategy": "A_epmc",
                    "wave": wave,
                    "server": server,
                    "title": title,
                    "venue": venue,
                    "pub_year": pub_year,
                    "doi": doi,
                    "pmcid": pmcid,
                    "preprint_doi": preprint_doi,
                    "preprint_date": preprint_date,
                    "abstract": abstract,
                    "pdf_urls": pdf_urls,
                    "hint_repos": abs_gh,
                    "hint_theme": theme,
                    "has_abs_gh": bool(abs_gh),
                    "has_non_genomics": bool(NON_GENOMICS_BME_RE.search(f"{title} {abstract}")),
                })
                kept_j += 1
            log(f"  [EPMC] {venue:42s} ({ej}): raw={len(rows):4d} kept={kept_j:4d}")

    stats["epmc_total_kept"] = len(cands)
    log(f"[Phase 1] EPMC sweep done in {time.time() - t0:.1f}s: {len(cands)} candidates ({stats['epmc_matched_local_preprint']} instant bioRxiv/medRxiv hits)")
    return cands, dict(stats)


# ---------------------------------------------------------------------------
# 7. Fast PDF Resolver: Unpaywall (100k/day) + Direct bioRxiv/medRxiv + arXiv
# ---------------------------------------------------------------------------

def enrich_pdfs_via_unpaywall(
    epmc_cands: list[dict[str, Any]],
    max_lookups: int = 1800,
    max_workers: int = 12,
) -> int:
    """Resolve downloadable OA PDFs (arXiv, medRxiv/bioRxiv early CDN, IOPscience, Zenodo,
    university OA repos) via Unpaywall for EPMC candidates that do NOT already have a PDF URL.
    Includes a circuit-breaker if repeated 429s ever occur."""
    # Prioritize Wave 1 core BME journals, then non-genomics Wave 2, then rest
    unresolved = [c for c in epmc_cands if not c.get("pdf_urls") and c.get("doi")]
    unresolved.sort(
        key=lambda c: (
            c.get("wave", 2),
            0 if c.get("has_abs_gh") else 1,
            0 if c.get("has_non_genomics") else 1,
        )
    )
    targets = unresolved[:max_lookups]
    if not targets:
        return 0

    t0 = time.time()
    log(f"[Resolver] Unpaywall lookup for {len(targets)} unresolved EPMC DOIs ({max_workers} threads)...")
    resolved_papers = 0
    done_cnt = 0
    consec_429 = 0
    aborted = False
    lock = threading.Lock()

    def _query_one(c: dict[str, Any]) -> None:
        nonlocal resolved_papers, done_cnt, consec_429, aborted
        with lock:
            if aborted:
                return
        doi = c["doi"]
        u = f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi, safe='')}?email=bmebench@example.org"
        code, data = http_get_bytes(u, headers={"User-Agent": OA_UA}, timeout=12, max_bytes=512_000, retries=2)
        added_here = 0
        if code == 200 and data:
            try:
                d = json.loads(data.decode("utf-8", errors="ignore"))
            except Exception:
                d = None
            if isinstance(d, dict):
                new_pdfs: list[str] = []
                for loc in d.get("oa_locations") or []:
                    pu = str(loc.get("url_for_pdf") or "").strip()
                    if not pu or is_blocked_pdf_url(pu):
                        continue
                    pu = core.normalize_pdf_url(pu)
                    if pu not in new_pdfs:
                        new_pdfs.append(pu)
                if new_pdfs:
                    c["pdf_urls"].extend(new_pdfs)
                    added_here = 1
        with lock:
            done_cnt += 1
            if code == 429:
                consec_429 += 1
                if consec_429 >= 8 and not aborted:
                    aborted = True
                    log("[Resolver] Unpaywall circuit-breaker triggered after 8 consecutive 429s; continuing immediately!")
            else:
                consec_429 = 0
            resolved_papers += added_here
            if done_cnt % 250 == 0 or done_cnt == len(targets):
                log(f"  [Unpaywall] {done_cnt}/{len(targets)} queried | resolved={resolved_papers} ({time.time() - t0:.1f}s)")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_query_one, c) for c in targets]
        for fut in concurrent.futures.as_completed(futs):
            try:
                fut.result()
            except Exception:
                pass

    log(f"[Resolver] Unpaywall done in {time.time() - t0:.1f}s -> resolved {resolved_papers}/{len(targets)} EPMC papers")
    return resolved_papers


def resolve_missing_wave1_via_biorxiv_and_arxiv(epmc_cands: list[dict[str, Any]], max_lookups: int = 240) -> int:
    """For high-value Wave 1 BME EPMC candidates that STILL have no downloadable PDF after
    local index + Unpaywall, try direct api.biorxiv.org/pubs/{biorxiv,medrxiv}/{doi}
    and arXiv exact-title search."""
    missing = [
        c for c in epmc_cands
        if not c["pdf_urls"] and c.get("wave") == 1
    ][:max_lookups]
    if not missing:
        return 0

    t0 = time.time()
    log(f"[Resolver] Secondary bioRxiv/medRxiv DOI + arXiv title rescue for {len(missing)} Wave-1 BME papers...")
    rescued = 0
    done_cnt = 0
    lock = threading.Lock()

    def _rescue_one(c: dict[str, Any]) -> bool:
        nonlocal rescued, done_cnt
        ok = False
        doi = c.get("doi") or ""
        # 1) Direct bioRxiv / medRxiv DOI API lookup
        if doi:
            for srv in ("biorxiv", "medrxiv"):
                d = http_get_json(f"https://api.biorxiv.org/pubs/{srv}/{doi}", timeout=10, retries=1)
                if isinstance(d, dict) and d.get("collection"):
                    item = d["collection"][0]
                    pdoi = str(item.get("preprint_doi") or "")
                    pdate = str(item.get("preprint_date") or "")
                    ep = build_early_preprint_pdf(srv, pdoi, pdate)
                    if ep:
                        with lock:
                            c["pdf_urls"].append(ep)
                            c["server"] = srv
                            c["preprint_doi"] = pdoi
                            c["preprint_date"] = pdate
                        ok = True
                        break

        # 2) arXiv exact-title search (great for brand-new 2025/2026 IEEE TMI, MedIA, JBHI, TBME, NMI, Med Phys)
        if not ok:
            title = c.get("title") or ""
            words = [w for w in re.findall(r"[A-Za-z0-9]+", title) if len(w) >= 3][:8]
            if len(words) >= 4:
                q = " AND ".join(f"ti:{w}" for w in words[:6])
                u = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": q, "max_results": "3"})
                code, data = http_get_bytes(u, headers={"User-Agent": OA_UA}, timeout=12, max_bytes=200_000, retries=1)
                if code == 200 and data:
                    xml = data.decode("utf-8", errors="ignore")
                    nt_target = set(core.norm_title(title).split())
                    for entry in re.findall(r"<entry>(.*?)</entry>", xml, re.S):
                        m_id = re.search(r"<id>https?://arxiv\.org/abs/([^<]+)</id>", entry)
                        m_ti = re.search(r"<title>(.*?)</title>", entry, re.S)
                        if not m_id or not m_ti:
                            continue
                        nt_ax = set(core.norm_title(m_ti.group(1)).split())
                        if not nt_target or not nt_ax:
                            continue
                        jacc = len(nt_target & nt_ax) / max(1, len(nt_target | nt_ax))
                        if jacc >= 0.78:
                            ax_id = m_id.group(1).strip()
                            with lock:
                                c["pdf_urls"].append(f"https://arxiv.org/pdf/{ax_id}.pdf")
                            ok = True
                            break
        with lock:
            done_cnt += 1
            if ok:
                rescued += 1
            if done_cnt % 60 == 0 or done_cnt == len(missing):
                log(f"  [Rescue] {done_cnt}/{len(missing)} checked | rescued={rescued} ({time.time() - t0:.1f}s)")
        return ok

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(_rescue_one, missing))

    log(f"[Resolver] Secondary rescue done in {time.time() - t0:.1f}s -> rescued {rescued}/{len(missing)} papers")
    return rescued


# ---------------------------------------------------------------------------
# 8. On-Demand Europe PMC fullTextXML GitHub Hint Extraction
# ---------------------------------------------------------------------------

def fetch_epmc_fulltext_github_hints(pmcid: str) -> list[str]:
    if not pmcid or not pmcid.upper().startswith("PMC"):
        return []
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
    code, data = http_get_bytes(url, headers={"User-Agent": OA_UA}, timeout=14, max_bytes=4 * 1024 * 1024, retries=2)
    if code != 200 or not data:
        return []
    xml = data.decode("utf-8", errors="ignore")
    return extract_github_hints_from_text(xml)


# ---------------------------------------------------------------------------
# 9. Balanced Queue Builder (Theme & Host Round-Robin Interleaving)
# ---------------------------------------------------------------------------

def build_balanced_verification_queue(
    epmc_cands: list[dict[str, Any]],
    strat_b_cands: list[dict[str, Any]],
    existing_titles: set[str],
    existing_dois: set[str],
    max_total: int,
    max_t05_share: float = 0.28,
) -> list[dict[str, Any]]:
    """Merge Strategy A & Strategy B, deduplicate, sort PDF URLs by reliability,
    and interleave round-robin across all 10 EMBC themes so every theme & venue
    gets fast, balanced harvesting (and bioRxiv isn't burst-throttled)."""
    merged: list[dict[str, Any]] = []
    seen_t: set[str] = set(existing_titles)
    seen_d: set[str] = set(existing_dois)

    def _add_cand(c: dict[str, Any]) -> None:
        urls = [u for u in c.get("pdf_urls") or [] if not is_blocked_pdf_url(u)]
        if not urls:
            return
        nt = core.norm_title(c["title"])
        doi = (c.get("doi") or "").strip().lower()
        if nt in seen_t or (doi and doi in seen_d):
            return
        seen_t.add(nt)
        if doi:
            seen_d.add(doi)
        # Rank PDF URLs: arXiv -> medRxiv early -> IOP -> Zenodo -> institutional -> bioRxiv early
        urls = sorted(dict.fromkeys(urls), key=pdf_url_priority)
        c["pdf_urls"] = urls
        merged.append(c)

    # Strategy A first (guaranteed github/gitlab in EPMC full text!), Wave 1 before Wave 2
    epmc_sorted = sorted(
        epmc_cands,
        key=lambda c: (
            c.get("wave", 2),
            0 if c.get("has_abs_gh") else 1,
            0 if c.get("has_non_genomics") else 1,
            pdf_url_priority(c["pdf_urls"][0])[0] if c.get("pdf_urls") else 99,
        ),
    )
    for c in epmc_sorted:
        _add_cand(c)

    # Strategy B next: (1) explicit github/gitlab in preprint_abstract FIRST,
    # (2) medRxiv & non-genomics BME engineering venues, (3) other computational papers
    strat_b_sorted = sorted(
        strat_b_cands,
        key=lambda c: (
            0 if c.get("has_abs_gh") else 1,
            0 if c.get("server") == "medrxiv" else 1,
            0 if c.get("has_non_genomics") else 1,
            0 if c.get("venue") not in T05_HEAVY_VENUES else 1,
            pdf_url_priority(c["pdf_urls"][0])[0] if c.get("pdf_urls") else 99,
        ),
    )
    for c in strat_b_sorted:
        _add_cand(c)

    # Bucket by (priority_tier, hint_theme) and round-robin interleave across themes!
    # Priority tier 0: Strategy A OR Strategy B with github/gitlab right in abstract (highest hit rate!)
    # Priority tier 1: Strategy B medRxiv + non-T05 BME computational papers
    # Priority tier 2: Strategy B T05-heavy computational biology papers
    buckets_by_tier: list[dict[str, collections.deque[dict[str, Any]]]] = [
        collections.defaultdict(collections.deque),
        collections.defaultdict(collections.deque),
        collections.defaultdict(collections.deque),
    ]
    for c in merged:
        th = c.get("hint_theme") or "T05_CSB"
        if c["strategy"] == "A_epmc" or c.get("has_abs_gh"):
            tier = 0
        elif c.get("server") == "medrxiv" or (th != "T05_CSB" and c["venue"] not in T05_HEAVY_VENUES):
            tier = 1
        else:
            tier = 2
        buckets_by_tier[tier][th].append(c)

    theme_order = [
        "T03_MIC", "T02_BIIP_TECH", "T07_NRE", "T01_BSP", "T06_CPS",
        "T08_BSWS", "T09_BRB", "T10_TDST", "T11_BHI", "T05_CSB",
    ]
    queue: list[dict[str, Any]] = []
    t05_cap = int(max_total * max_t05_share)
    t05_added = 0

    for tier_buckets in buckets_by_tier:
        while len(queue) < max_total:
            progressed = False
            for th in theme_order:
                dq = tier_buckets.get(th)
                if not dq:
                    continue
                if th == "T05_CSB" and t05_added >= t05_cap:
                    continue
                item = dq.popleft()
                queue.append(item)
                if th == "T05_CSB":
                    t05_added += 1
                progressed = True
                if len(queue) >= max_total:
                    break
            if not progressed:
                break

    # If still room below max_total, drain any remaining T05 tier-0/1 items
    if len(queue) < max_total:
        for tier_buckets in buckets_by_tier:
            dq = tier_buckets.get("T05_CSB")
            while dq and len(queue) < max_total:
                queue.append(dq.popleft())

    return queue


# ---------------------------------------------------------------------------
# 10. Multi-Threaded Verification Engine
# ---------------------------------------------------------------------------

def run_verification_pool(
    queue: list[dict[str, Any]],
    workers: int,
    stats_out: dict[str, Any],
    phase_stats: dict[str, Any],
) -> None:
    local_seen_repos, local_seen_titles, local_seen_dois = core.load_dedup_state()
    state_lock = threading.Lock()
    inflight_slugs: set[str] = set()

    counters = collections.Counter()
    by_venue = collections.Counter()
    by_year = collections.Counter()
    by_strategy = collections.Counter()
    by_theme = collections.Counter()
    by_pdf_host = collections.Counter()
    verified_records_brief: list[dict[str, Any]] = []
    t_start = time.time()

    def _write_summary(final: bool = False) -> None:
        with state_lock:
            payload = {
                "status": "completed" if final else "running",
                "updated_utc": core.utc_now(),
                "elapsed_sec": round(time.time() - t_start, 1),
                "workers": workers,
                "phase_metadata": phase_stats,
                "queue_size": len(queue),
                "processed": counters["processed"],
                "pdf_downloaded": counters["pdf_downloaded"],
                "pdf_download_failed": counters["pdf_download_failed"],
                "epmc_xml_rescues_attempted": counters["epmc_xml_rescues_attempted"],
                "epmc_xml_hints_found": counters["epmc_xml_hints_found"],
                "verified_total": counters["verified"],
                "verified_by_year": dict(sorted(by_year.items())),
                "verified_by_strategy": dict(sorted(by_strategy.items())),
                "verified_by_theme_hint": dict(sorted(by_theme.items())),
                "verified_by_pdf_host": dict(by_pdf_host.most_common(20)),
                "verified_by_venue": dict(sorted(by_venue.items(), key=lambda kv: (-kv[1], kv[0]))),
                "sample_verified": verified_records_brief[:30],
            }
            stats_out.clear()
            stats_out.update(payload)
            tmp = SUMMARY_PATH.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
            tmp.replace(SUMMARY_PATH)

    def _process_one(c: dict[str, Any]) -> None:
        title = c["title"]
        venue = c["venue"]
        pub_year = int(c["pub_year"])
        doi = (c.get("doi") or "").strip().lower()
        strat = c["strategy"]

        # Strict 100% enforcement before doing any work
        if pub_year not in (2025, 2026) or venue not in core.VENUE_TIERS:
            return

        nt = core.norm_title(title)
        slug = core.make_slug(venue, pub_year, title)
        final_dir = core.PREFETCH_ROOT / slug

        with state_lock:
            if nt in local_seen_titles or (doi and doi in local_seen_dois) or slug in inflight_slugs:
                counters["skipped_dedup"] += 1
                return
            inflight_slugs.add(slug)

        try:
            # Fast cross-worker dedup check: new bme_harvest_core atomically moves .tmp -> final_dir
            if final_dir.exists():
                with state_lock:
                    local_seen_titles.add(nt)
                    if doi:
                        local_seen_dois.add(doi)
                    counters["skipped_dedup"] += 1
                return

            urls_to_try = list(c.get("pdf_urls") or [])
            if not urls_to_try:
                with state_lock:
                    counters["processed"] += 1
                return

            hint_repos = list(c.get("hint_repos") or [])
            pmcid = c.get("pmcid") or ""
            source_channel = f"subagent3_{strat}"

            def _try_verify(pdf_url: str, hints: list[str]) -> dict[str, Any] | None:
                host = urllib.parse.urlparse(pdf_url).netloc.lower()
                THROTTLE.wait(host)
                cand_payload = {
                    "title": title,
                    "venue": venue,
                    "pub_year": pub_year,
                    "pdf_url": pdf_url,
                    "doi": doi,
                    "abstract": c.get("abstract") or "",
                    "hint_repos": hints,
                    "hint_theme": c.get("hint_theme") or "",
                }
                return core.verify_and_store_seed(
                    cand_payload,
                    source_channel=source_channel,
                    local_seen_repos=local_seen_repos,
                    local_seen_titles=local_seen_titles,
                    min_pages=5,
                )

            chosen_pdf_url = urls_to_try[0]
            rec = _try_verify(chosen_pdf_url, hint_repos)

            # Fallback 1: if primary URL failed (e.g., institutional repo 403/HTML or older early URL)
            # and we have a second distinct candidate PDF URL, try it!
            if rec is None and not final_dir.exists() and len(urls_to_try) >= 2:
                chosen_pdf_url = urls_to_try[1]
                rec = _try_verify(chosen_pdf_url, hint_repos)

            # Fallback 2: for Strategy A EPMC papers with a PMCID that had no abstract GitHub URL,
            # rescue the official published GitHub/GitLab URL from Europe PMC fullTextXML!
            if rec is None and not final_dir.exists() and pmcid and not hint_repos:
                with state_lock:
                    counters["epmc_xml_rescues_attempted"] += 1
                xml_hints = fetch_epmc_fulltext_github_hints(pmcid)
                if xml_hints:
                    with state_lock:
                        counters["epmc_xml_hints_found"] += 1
                    chosen_pdf_url = urls_to_try[0]
                    rec = _try_verify(chosen_pdf_url, xml_hints)

            with state_lock:
                counters["processed"] += 1
                if rec:
                    counters["pdf_downloaded"] += 1
                    if doi:
                        local_seen_dois.add(doi)
                    counters["verified"] += 1
                    by_venue[rec["venue"]] += 1
                    by_year[str(rec["pub_year"])] += 1
                    by_strategy[strat] += 1
                    by_theme[rec.get("hint_theme") or "unknown"] += 1
                    host = urllib.parse.urlparse(chosen_pdf_url).netloc.lower()
                    by_pdf_host[host] += 1
                    verified_records_brief.append({
                        "slug": rec["slug"],
                        "venue": rec["venue"],
                        "pub_year": rec["pub_year"],
                        "repo_url": rec["repo_url"],
                        "strategy": strat,
                        "hint_theme": rec.get("hint_theme", ""),
                        "title": rec["title"][:110],
                    })
                    v_now = counters["verified"]
                    if v_now <= 15 or v_now % 15 == 0:
                        log(
                            f"  [VERIFIED #{v_now:4d}] ({rec['pub_year']} | {rec['venue']} | {strat} | {rec.get('hint_theme','')}) "
                            f"{rec['repo_url']} <- {rec['title'][:65]}"
                        )
                p_now = counters["processed"]
                should_flush = (p_now % 40 == 0)
                should_refresh_dedup = (p_now % 160 == 0)

            if should_refresh_dedup:
                g_repos, g_titles, g_dois = core.load_dedup_state()
                with state_lock:
                    local_seen_repos.update(g_repos)
                    local_seen_titles.update(g_titles)
                    local_seen_dois.update(g_dois)

            if should_flush:
                _write_summary(final=False)
                log(
                    f"[Progress] {p_now}/{len(queue)} processed | VERIFIED={counters['verified']} "
                    f"| xml_rescues={counters['epmc_xml_hints_found']}/{counters['epmc_xml_rescues_attempted']} "
                    f"| skip_dedup={counters['skipped_dedup']} | elapsed={time.time() - t_start:.0f}s"
                )
        finally:
            with state_lock:
                inflight_slugs.discard(slug)

    log(f"[Phase 2] Launching verification pool: {len(queue)} candidates across {workers} threads...")
    _write_summary(final=False)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_one, c) for c in queue]
        for fut in concurrent.futures.as_completed(futs):
            try:
                fut.result()
            except Exception as e:
                log(f"[WARN] worker exception: {e}")

    _write_summary(final=True)


# ---------------------------------------------------------------------------
# 11. Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="bioRxiv/medRxiv & EuropePMC 2025-2026 BME Harvester")
    parser.add_argument("--workers", type=int, default=16, help="Concurrent verification/clone threads (default 16)")
    parser.add_argument("--max-queue", type=int, default=4200, help="Max total candidates to verify (default 4200)")
    parser.add_argument("--max-t05-share", type=float, default=0.30, help="Target max share of T05_CSB in round-robin queue")
    parser.add_argument("--unpaywall-limit", type=int, default=1600, help="Max unresolved EPMC DOIs to query via Unpaywall")
    parser.add_argument("--use-cache", action="store_true", help="Reuse cached Phase 0+1 metadata if present")
    parser.add_argument("--dry-run", action="store_true", help="Collect metadata and build queue without downloading PDFs")
    args = parser.parse_args()

    core.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    core.PREFETCH_ROOT.mkdir(parents=True, exist_ok=True)
    core.SEEDS_DIR.mkdir(parents=True, exist_ok=True)

    log("=" * 72)
    log(f"Starting Subagent 3 Harvester (workers={args.workers}, max_queue={args.max_queue})")
    log("=" * 72)

    if args.use_cache and META_CACHE_PATH.exists():
        log(f"[Cache] Loading Phase 0+1 metadata from {META_CACHE_PATH}...")
        cache = json.loads(META_CACHE_PATH.read_text())
        strat_b_cands = cache["strat_b_cands"]
        epmc_cands = cache["epmc_cands"]
        b_stats = cache["b_stats"]
        a_stats = cache["a_stats"]
        preprint_index_size = cache["preprint_index_size"]
        upw_resolved = cache.get("upw_resolved", 0)
        wave1_rescued = cache.get("wave1_rescued", 0)
    else:
        # Phase 0: Complete 2025-2026 medRxiv + bioRxiv published-papers sweep
        preprint_by_pub_doi, strat_b_cands, b_stats = sweep_biorxiv_medrxiv_2025_2026(max_meta_workers=8)
        preprint_index_size = len(preprint_by_pub_doi)

        # Phase 1: Europe PMC full-text github/gitlab search across all 36 journals
        epmc_cands, a_stats = sweep_epmc_strategy_a(preprint_by_pub_doi)

        # Fast Unpaywall resolution for unresolved EPMC DOIs (100k/day free, zero OpenAlex/arXiv-API contention!)
        upw_resolved = enrich_pdfs_via_unpaywall(epmc_cands, max_lookups=args.unpaywall_limit, max_workers=12)
        wave1_rescued = 0

        # Persist metadata cache for instant restarts/follow-up waves
        try:
            tmp_c = META_CACHE_PATH.with_suffix(".json.tmp")
            tmp_c.write_text(json.dumps({
                "created_utc": core.utc_now(),
                "preprint_index_size": preprint_index_size,
                "b_stats": b_stats,
                "a_stats": a_stats,
                "upw_resolved": upw_resolved,
                "wave1_rescued": wave1_rescued,
                "epmc_cands": epmc_cands,
                "strat_b_cands": strat_b_cands,
            }, ensure_ascii=False))
            tmp_c.replace(META_CACHE_PATH)
            log(f"[Cache] Saved Phase 0+1 metadata cache -> {META_CACHE_PATH}")
        except Exception as e:
            log(f"[WARN] Could not write metadata cache: {e}")

    # Fresh dedup load right before building the verification queue (sibling workers may have added seeds!)
    existing_repos, existing_titles, existing_dois = core.load_dedup_state()
    log(f"[Dedup] Fresh VERIFIED_SEEDS state: repos={len(existing_repos)}, titles={len(existing_titles)}, dois={len(existing_dois)}")

    # Build balanced, deduplicated verification queue
    queue = build_balanced_verification_queue(
        epmc_cands=epmc_cands,
        strat_b_cands=strat_b_cands,
        existing_titles=existing_titles,
        existing_dois=existing_dois,
        max_total=args.max_queue,
        max_t05_share=args.max_t05_share,
    )

    q_by_strat = collections.Counter(c["strategy"] for c in queue)
    q_by_theme = collections.Counter(c["hint_theme"] for c in queue)
    q_by_venue = collections.Counter(c["venue"] for c in queue)
    q_by_year = collections.Counter(str(c["pub_year"]) for c in queue)
    q_by_host = collections.Counter(urllib.parse.urlparse(c["pdf_urls"][0]).netloc.lower() for c in queue)

    phase_stats = {
        "strategy_b_sweep": b_stats,
        "strategy_a_epmc": a_stats,
        "preprint_doi_index_size": preprint_index_size,
        "unpaywall_resolved": upw_resolved,
        "wave1_secondary_rescued": wave1_rescued,
        "epmc_with_resolvable_pdf": sum(1 for c in epmc_cands if any(not is_blocked_pdf_url(u) for u in c["pdf_urls"])),
        "queue_by_strategy": dict(q_by_strat),
        "queue_by_theme_hint": dict(sorted(q_by_theme.items())),
        "queue_by_year": dict(sorted(q_by_year.items())),
        "queue_by_primary_host": dict(q_by_host.most_common(15)),
        "queue_by_venue": dict(sorted(q_by_venue.items(), key=lambda kv: (-kv[1], kv[0]))),
    }

    log(f"[Queue Ready] total={len(queue)} | by_strat={dict(q_by_strat)} | by_year={dict(q_by_year)}")
    log(f"[Queue Themes] {dict(sorted(q_by_theme.items()))}")
    log(f"[Queue Primary Hosts] {dict(q_by_host.most_common(10))}")

    if args.dry_run:
        SUMMARY_PATH.write_text(json.dumps({"status": "dry_run", "phase_metadata": phase_stats}, indent=2))
        log(f"[Dry-Run] Wrote {SUMMARY_PATH}")
        return

    final_summary: dict[str, Any] = {}
    run_verification_pool(queue, workers=args.workers, stats_out=final_summary, phase_stats=phase_stats)

    log("=" * 72)
    log(
        f"DONE! Processed={final_summary.get('processed')} | PDF_OK={final_summary.get('pdf_downloaded')} "
        f"| VERIFIED={final_summary.get('verified_total')} | Year={final_summary.get('verified_by_year')} "
        f"| Strategy={final_summary.get('verified_by_strategy')}"
    )
    log(f"Summary saved to {SUMMARY_PATH}")
    log("=" * 72)


if __name__ == "__main__":
    main()
