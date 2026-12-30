#!/usr/bin/env python3
"""Wave-3 Precision Booster for the 3 Under-50 EMBC Themes + rPPG:
  1. T06_CPS  (Cardiopulmonary Systems & Physiology-based Engineering)
  2. T10_TDST (Therapeutic & Diagnostic Technologies)
  3. T08_BSWS (Wearable Biomedical Sensors, Ubiquitous Computing, HMI & rPPG)

ZERO OpenAlex, ZERO Semantic Scholar, ZERO export.arxiv.org!
Channels:
  A. Crossref API (api.crossref.org/works, polite pool + 1.0s spacing + retry)
     across targeted 2025-2026 ISSNs & conferences (IMWUT, IEEE TMC, IEEE JBHI,
     IEEE TBME, IEEE TIP, IEEE TPAMI, IEEE TNSRE, AAAI, MobiCom, MobiSys, SenSys,
     CVPR, ICCV, ACM MM, MICCAI, PMB, Medical Physics, CMAME, ABME, BMMB,
     Journal of Biomechanics, Nature Biomedical Engineering, Science Translational
     Medicine, Nature Communications, npj Digital Medicine)
     -> Unpaywall (url_for_pdf + arXiv/bioRxiv conversion + institutional
        citation_pdf_url extraction) + rate-limited IOPScience direct PDF +
        api.biorxiv.org/pubs/{biorxiv,medrxiv}/{doi}.
  B. Europe PMC precision sweeps (including non-github-index-restricted sweeps
     for high-OA/IOP/arXiv journals like PMB, MedPhys, TBME, JBHI, ABME, BMMB,
     JBiomech, npjDM, NatBME, SciTranslMed, plus strict-phrase rPPG/CPS/TDST
     sweeps on NatComm/SciAdv/PNAS).

Writes verified seeds atomically via bme_harvest_core.verify_and_store_seed
with 16 concurrent threads, and saves summary JSON to:
  /data/shared/benchmarks/bme-bench/logs/worker_wave3_3themes_summary.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import html
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, "/data/shared/benchmarks/bme-bench/scripts")
import bme_harvest_core as core

SOURCE_CHANNEL = "wave3_3themes_booster"
LOG_PATH = core.LOGS_DIR / "worker_wave3_3themes.log"
CANDS_PATH = core.LOGS_DIR / "worker_wave3_3themes_candidates.jsonl"
SUMMARY_PATH = core.LOGS_DIR / "worker_wave3_3themes_summary.json"

MAILTO = "bmebench@example.org"
CR_UA = f"BME-Bench-Harvester/1.0 (mailto:{MAILTO})"
BROWSER_UA = "Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36"

_LOG_LOCK = threading.Lock()
_CR_LOCK = threading.Lock()
_LAST_CR_TS = 0.0
_IOP_LOCK = threading.Lock()
_LAST_IOP_TS = 0.0
_DEDUP_LOCK = threading.Lock()
_LAST_DEDUP_REFRESH_TS = 0.0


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
# Strict Venue Mapping (ISSN + Container-Title -> core.VENUE_TIERS)
# ---------------------------------------------------------------------------
ISSN_TO_VENUE: dict[str, str] = {
    # Tier 1
    "0028-0836": "Nature", "1476-4687": "Nature",
    "0036-8075": "Science", "1095-9203": "Science",
    "0092-8674": "Cell", "1097-4172": "Cell",
    "2157-846X": "Nature Biomedical Engineering",
    "1548-7091": "Nature Methods", "1548-7105": "Nature Methods",
    "1087-0156": "Nature Biotechnology", "1546-1696": "Nature Biotechnology",
    "2522-5839": "Nature Machine Intelligence",
    "2662-8457": "Nature Computational Science",
    "1749-4885": "Nature Photonics", "1749-4893": "Nature Photonics",
    "1078-8956": "Nature Medicine", "1546-170X": "Nature Medicine",
    "2470-9476": "Science Robotics",
    "1946-6234": "Science Translational Medicine", "1946-6242": "Science Translational Medicine",
    "2041-1723": "Nature Communications",
    "2375-2548": "Science Advances",
    "0027-8424": "PNAS", "1091-6490": "PNAS",
    # Tier 2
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
    "0094-2405": "Medical Physics", "2473-4209": "Medical Physics",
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
    # Tier 3
    "2374-3468": "AAAI", "2159-5399": "AAAI",
    "0162-8828": "IEEE TPAMI", "1939-3539": "IEEE TPAMI",
    "1057-7149": "IEEE TIP", "1941-0042": "IEEE TIP",
    "1536-1233": "IEEE TMC", "1558-0660": "IEEE TMC",
    "2474-9567": "UbiComp/IMWUT",
}

EXACT_TITLE_TO_VENUE: dict[str, str] = {
    "nature": "Nature",
    "science": "Science",
    "science (new york, n.y.)": "Science",
    "cell": "Cell",
    "nature biomedical engineering": "Nature Biomedical Engineering",
    "nature methods": "Nature Methods",
    "nature biotechnology": "Nature Biotechnology",
    "nature machine intelligence": "Nature Machine Intelligence",
    "nature computational science": "Nature Computational Science",
    "nature photonics": "Nature Photonics",
    "nature medicine": "Nature Medicine",
    "science robotics": "Science Robotics",
    "science translational medicine": "Science Translational Medicine",
    "nature communications": "Nature Communications",
    "science advances": "Science Advances",
    "proceedings of the national academy of sciences of the united states of america": "PNAS",
    "proceedings of the national academy of sciences": "PNAS",
    "ieee transactions on medical imaging": "IEEE TMI",
    "medical image analysis": "Medical Image Analysis",
    "magnetic resonance in medicine": "Magnetic Resonance in Medicine",
    "optica": "Optica",
    "light, science & applications": "Light: Science & Applications",
    "light: science & applications": "Light: Science & Applications",
    "biomedical optics express": "Biomedical Optics Express",
    "ieee transactions on bio-medical engineering": "IEEE TBME",
    "ieee transactions on biomedical engineering": "IEEE TBME",
    "ieee transactions on neural systems and rehabilitation engineering": "IEEE TNSRE",
    "ieee transactions on neural systems and rehabilitation engineering : a publication of the ieee engineering in medicine and biology society": "IEEE TNSRE",
    "ieee journal of biomedical and health informatics": "IEEE JBHI",
    "journal of neural engineering": "Journal of Neural Engineering",
    "journal of the american medical informatics association : jamia": "JAMIA",
    "journal of the american medical informatics association": "JAMIA",
    "npj digital medicine": "npj Digital Medicine",
    "computer methods in applied mechanics and engineering": "CMAME",
    "biomechanics and modeling in mechanobiology": "Biomechanics and Modeling in Mechanobiology",
    "journal of biomechanics": "Journal of Biomechanics",
    "medical physics": "Medical Physics",
    "physics in medicine and biology": "Physics in Medicine & Biology",
    "physics in medicine & biology": "Physics in Medicine & Biology",
    "annals of biomedical engineering": "Annals of Biomedical Engineering",
    "ieee transactions on robotics": "IEEE T-RO",
    "international journal of robotics research": "IJRR",
    "the international journal of robotics research": "IJRR",
    "ieee transactions on medical robotics and bionics": "IEEE TMRB",
    "proceedings of the aaai conference on artificial intelligence": "AAAI",
    "ieee transactions on pattern analysis and machine intelligence": "IEEE TPAMI",
    "ieee transactions on image processing": "IEEE TIP",
    "ieee transactions on image processing : a publication of the ieee signal processing society": "IEEE TIP",
    "ieee transactions on mobile computing": "IEEE TMC",
    "proceedings of the acm on interactive, mobile, wearable and ubiquitous technologies": "UbiComp/IMWUT",
}

BAD_CONF_RE = re.compile(
    r"\b(workshop|workshops|adjunct|companion|poster|posters|demo|demonstration|short\s+paper|"
    r"doctoral\s+consortium|challenge|challenges|satellite|symposium\s+on.*workshop|findings)\b",
    re.I,
)

CONF_CONTAINER_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("MobiCom", re.compile(r"Annual\s+International\s+Conference\s+on\s+Mobile\s+Computing\s+and\s+Networking|\bMobiCom\b", re.I)),
    ("MobiSys", re.compile(r"International\s+Conference\s+on\s+Mobile\s+Systems,\s*Applications,?\s+and\s+Services|\bMobiSys\b", re.I)),
    ("SenSys", re.compile(r"Conference\s+on\s+Embedded\s+Networked\s+Sensor\s+Systems|\bSenSys\b", re.I)),
    ("CVPR", re.compile(r"Conference\s+on\s+Computer\s+Vision\s+and\s+Pattern\s+Recognition|\bCVPR\b", re.I)),
    ("ICCV", re.compile(r"International\s+Conference\s+on\s+Computer\s+Vision|\bICCV\b", re.I)),
    ("ACM MM", re.compile(r"ACM\s+International\s+Conference\s+on\s+Multimedia", re.I)),
    ("MICCAI", re.compile(r"Medical\s+Image\s+Computing\s+and\s+Computer[- ]Assisted\s+Intervention|\bMICCAI\b", re.I)),
    ("ISBI", re.compile(r"International\s+Symposium\s+on\s+Biomedical\s+Imaging|\bISBI\b", re.I)),
    ("AAAI", re.compile(r"AAAI\s+Conference\s+on\s+Artificial\s+Intelligence", re.I)),
]

for _v in set(ISSN_TO_VENUE.values()) | set(EXACT_TITLE_TO_VENUE.values()) | {v for v, _ in CONF_CONTAINER_RULES}:
    assert _v in core.VENUE_TIERS, f"{_v!r} not in core.VENUE_TIERS"


def map_crossref_venue(item: dict[str, Any], expected_venue: str | None = None) -> str | None:
    cts = [str(c).strip() for c in (item.get("container-title") or []) if c]
    ct_blob = " | ".join(cts)
    if BAD_CONF_RE.search(ct_blob):
        return None
    for issn in (item.get("ISSN") or []):
        v = ISSN_TO_VENUE.get(str(issn).strip().upper())
        if v:
            return v
    for ct in cts:
        ctl = " ".join(ct.lower().split())
        if ctl in EXACT_TITLE_TO_VENUE:
            return EXACT_TITLE_TO_VENUE[ctl]
    for v, pat in CONF_CONTAINER_RULES:
        if pat.search(ct_blob):
            if expected_venue and v != expected_venue:
                continue
            return v
    return None


def map_epmc_venue(rec: dict[str, Any]) -> str | None:
    ji = (rec.get("journalInfo") or {}).get("journal") or {}
    for k in ("issn", "essn"):
        val = (ji.get(k) or "").strip().upper()
        if val in ISSN_TO_VENUE:
            return ISSN_TO_VENUE[val]
    jtitle = " ".join((ji.get("title") or "").strip().lower().split())
    if jtitle in EXACT_TITLE_TO_VENUE:
        return EXACT_TITLE_TO_VENUE[jtitle]
    return None


# ---------------------------------------------------------------------------
# LASER-STRICT Regexes Aligned Directly with gpt-6-luna Rubric for the 3 Themes + rPPG
# ---------------------------------------------------------------------------
RPPG_RE = re.compile(
    r"\b(rppg|remote\s+photoplethysmogra\w*|imaging\s+photoplethysmogra\w*|ippg|"
    r"camera[- ]based\s+(?:heart\s+rate|pulse|vital|ppg|respirat|blood\s+pressure)|"
    r"facial\s+video.{0,40}(?:heart\s+rate|pulse|ppg|vital|blood\s+pressure)|"
    r"non[- ]contact\s+(?:heart\s+rate|pulse|ppg|vital|photoplethysmogra\w*))\b",
    re.I,
)

STRICT_T08_BSWS_RE = re.compile(
    r"\b(rppg|remote\s+photoplethysmogra\w*|imaging\s+photoplethysmogra\w*|ippg|"
    r"wearable\s+(?:ppg|ecg|eeg|emg|semg|sensor|health|vital|monitor|device|patch|ring|band|imu|biosensor|ultrasound|acoustic|sleep|respirat|blood\s+pressure|spo2|gait|hmi|interface|cardiac|biomedical)|"
    r"cuffless\s+(?:blood\s+pressure|bp)|blood\s+pressure.{0,35}(?:ppg|wearable|smartwatch|cuffless|rppg|wrist|smartphone|earable|radar|photoplethysmogra)|"
    r"smartwatch|smart\s+ring|earable|hearable|in[- ]ear\s+(?:ppg|ecg|eeg|sensing|vital|heart|health|sleep)|"
    r"wrist[- ]worn|wrist\s+ppg|photoplethysmogra\w*.{0,45}(?:wearable|wrist|motion|artifact|blood\s+pressure|spo2|cuffless|smartwatch|ring|edge|mobile|heart\s+rate)|"
    r"semg|surface\s+emg|surface\s+electromyogra\w*|myoelectric\s+(?:interface|gesture|decoding|wearable|control|hmi|hand|arm)|"
    r"contactless\s+(?:vital|heart\s+rate|respirat|breathing|sleep|monitoring|sensing|ecg|cardiac|blood\s+pressure)|"
    r"(?:mmwave|millimeter[- ]wave|radar|uwb|wi[- ]?fi|acoustic|ultrasonic|sonar|rf)\s+(?:vital|heart\s+rate|respirat|breathing|sleep|apnea|ecg|cardiac|health|pulse|blood\s+pressure)|"
    r"(?:vital\s+sign|heart\s+rate|respirat\w*|breathing|sleep\s+apnea).{0,35}(?:mmwave|radar|uwb|wi[- ]?fi|acoustic|earable|smartwatch|wearable|contactless|rppg|smartphone)|"
    r"ballistocardiogra\w*|seismocardiogra\w*|epidermal\s+(?:sensor|electronic|patch)|e[- ]skin|electronic\s+skin|"
    r"smart\s+textile|textile\s+sensor|ubiquitous\s+health|mobile\s+health\s+sensing|"
    r"smartphone.{0,35}(?:ppg|vital|heart\s+rate|spo2|blood\s+pressure|spirometr|respirat|auscultat|cough|sleep)|"
    r"\bimu\b.{0,35}(?:wearable|gait|rehab|parkinson|tremor|fall|posture|joint\s+angle|health\s+monitor)|"
    r"wearable[- ]free\s+(?:heart\s+rate|vital|respirat|sleep|monitoring))\b",
    re.I,
)

STRICT_T10_TDST_RE = re.compile(
    r"\b(radiotherap\w*|radiation\s+therapy|imrt|vmat|proton\s+therapy|carbon[- ]ion\s+therapy|brachytherap\w*|"
    r"flash\s+(?:radiotherap|proton|dose)|fluence\s+map|beam\s+angle\s+optimiz\w*|mr[- ]linac|linac|"
    r"dose\s+(?:optimiz\w*|predict\w*|calculat\w*|distribut\w*|planning|volume\s+histogram|deposition|reconstruction|verification|tracking|engine)|"
    r"treatment\s+planning.{0,35}(?:radiat|radiotherap|proton|dose|beam|ablation|hifu|brachy|imrt|vmat)|"
    r"dvh|dosimetr\w*|adaptive\s+radiotherap\w*|pencil\s+beam\s+scanning|"
    r"monte\s+carlo.{0,35}(?:dose|radiotherap|proton|brachy|linac|photon\s+therapy)|"
    r"artificial\s+pancreas|automated\s+insulin|closed[- ]loop\s+(?:insulin|glucose|glycemic|anesthesia|anaesthesia|propofol|vasopressor|drug\s+delivery|therapy|infusion)|"
    r"insulin\s+(?:dosing|control|mpc|bolus|pump|delivery|therapy)|glycemic\s+control|"
    r"blood\s+glucose.{0,35}(?:control|insulin|mpc|reinforcement\s+learning|pump|closed[- ]loop)|"
    r"propofol|anesthesia\s+(?:control|depth|closed[- ]loop|titrat\w*)|vasopressor\s+(?:control|dosing|titrat\w*|policy)|"
    r"hifu|focused\s+ultrasound.{0,35}(?:ablat|therap|focus|simulat|skull|thermal|neuromod)|"
    r"thermal\s+ablation|radiofrequency\s+ablation|rf\s+ablation|microwave\s+ablation|cryoablation|"
    r"laser\s+ablation|irreversible\s+electroporation|photodynamic\s+therapy|"
    r"point[- ]of[- ]care\s+(?:diagnostic|device|microfluidic|biosensor|assay)|"
    r"microfluidic\s+(?:diagnostic|biosensor|point[- ]of[- ]care|sorting|chip.*diagnostic)|"
    r"pharmacokinetic|pharmacodynamic|pk/pd|pkpd|controlled\s+drug\s+delivery)\b",
    re.I,
)

STRICT_T06_CPS_RE = re.compile(
    r"\b(hemodynamic\w*|haemodynamic\w*|blood\s+flow|wall\s+shear\s+stress|\bwss\b|fractional\s+flow\s+reserve|\bffr\b|"
    r"coronary\s+(?:cfd|flow|hemodyn|artery\s+flow|blood\s+flow)|"
    r"aortic\s+(?:cfd|flow|hemodyn|aneurysm.{0,30}(?:flow|stress|cfd|simulat|model)|dissection.{0,30}(?:flow|cfd|hemodyn))|"
    r"cardiac\s+(?:electrophysiolog\w*|mechanics|cfd|digital\s+twin|fluid|simulat\w*|biophys\w*|monodomain|bidomain|hemodyn)|"
    r"electrophysiolog\w*\s+(?:model|simulat|cardiac|atrial|ventricular|heart)|"
    r"myocardial\s+(?:mechanics|perfusion\s+model|electrophysiolog|strain\s+model|simulat)|"
    r"arrhythmia.{0,35}(?:model|simulat|biophys|mechanis|reentry|electrophysiolog)|"
    r"atrial\s+fibrillation.{0,35}(?:model|simulat|digital\s+twin|electrophysiolog|reentry)|"
    r"ecgi|electrocardiographic\s+imaging|"
    r"pulmonary\s+(?:mechanics|flow|cfd|ventilation\s+model|circulation|artery\s+flow|hemodyn)|"
    r"airway\s+(?:cfd|flow|mechanics|simulat|fluid)|"
    r"lung\s+(?:ventilation.{0,25}(?:model|simulat|cfd)|mechanics|cfd|airflow)|"
    r"respiratory\s+(?:mechanics|flow|ventilator|simulat|model|control)|mechanical\s+ventilat\w*.{0,30}(?:model|control|simulat|mechanics|lung)|"
    r"simvascular|opencarp|circadapt|4d\s+flow\s+mri|"
    r"fluid[- ]structure\s+interaction.{0,35}(?:aort|arter|heart|valve|cardiac|vascular|coronary|lung|airway|blood)|"
    r"heart\s+valve.{0,35}(?:cfd|flow|fluid|simulat|mechanics|hemodyn)|"
    r"arterial\s+(?:flow|hemodyn|pulse\s+wave|windkessel|compliance|tree\s+model|fluid)|"
    r"cerebral\s+(?:hemodyn|blood\s+flow.{0,25}(?:model|simulat|cfd)|aneurysm.{0,25}(?:cfd|flow|hemodyn))|"
    r"microvascular\s+(?:flow|hemodyn|network.{0,25}simulat)|cardiovascular\s+(?:cfd|fluid|digital\s+twin|hemodyn|mechanics|simulat))\b",
    re.I,
)

# Reject non-BME false hits like remote sensing / industrial ducts
NON_BME_TRAP_RE = re.compile(
    r"\b(remote\s+sensing|satellite\s+imag|hyperspectral|uav\b|autonomous\s+driv|duct\s+boundary|"
    r"wind\s+turbine|aerodynamic|airfoil|combustion|turbulent\s+channel|ocean\s+circulation|"
    r"wildfire|crop\s+yield|soil\s+moisture|concrete|steel\s+bridge|battery\s+thermal|"
    r"5g\s+beamforming|wireless\s+channel\s+estimation|smart\s+grid|traffic\s+flow)\b",
    re.I,
)


def classify_strict_3theme(title: str, abstract: str = "") -> tuple[str, bool]:
    """Return (theme_code, is_rppg) ONLY if strictly matching T06_CPS, T10_TDST, or T08_BSWS; else ('', False)."""
    blob = f"{title} {abstract[:1600]}"
    if NON_BME_TRAP_RE.search(title):
        return "", False
    is_rppg = bool(RPPG_RE.search(blob))
    if is_rppg:
        return "T08_BSWS", True
    # Check title first for strongest signal, then full blob
    for src in (title, blob):
        if STRICT_T06_CPS_RE.search(src):
            return "T06_CPS", False
        if STRICT_T10_TDST_RE.search(src):
            return "T10_TDST", False
        if STRICT_T08_BSWS_RE.search(src):
            return "T08_BSWS", False
    return "", False


# ---------------------------------------------------------------------------
# Network, Rate Limiting, Repo & PDF Resolution
# ---------------------------------------------------------------------------
REPO_URL_RE = re.compile(
    r"(?:https?://(?:www\.)?)?(github\.com|gitlab\.com)/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)",
    re.I,
)

BLOCKED_PDF_HOSTS = (
    "pmc.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov",
    "nature.com",
    "link.springer.com",
    "onlinelibrary.wiley.com",
    "sciencedirect.com",
    "academic.oup.com",
    "science.org",
    "ieeexplore.ieee.org",
    "dl.acm.org",
    "ojs.aaai.org",
    "pnas.org",
    "europepmc.org",
    "tandfonline.com",
    "journals.sagepub.com",
    "cell.com",
    "thelancet.com",
    "nejm.org",
    "jamanetwork.com",
    "bmj.com",
    "karger.com",
    "thieme-connect.com",
    "liebertpub.com",
    "annualreviews.org",
    "worldscientific.com",
    "royalsocietypublishing.org",
    "journals.physiology.org",
    "ahajournals.org",
    "jacc.org",
    "rsna.org",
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


def is_blocked_pdf_host(url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
    except Exception:
        return True
    if not host:
        return True
    for bh in BLOCKED_PDF_HOSTS:
        if host == bh or host.endswith("." + bh):
            return True
    return False


def http_get(url: str, ua: str = BROWSER_UA, timeout: int = 18, max_bytes: int = 10 * 1024 * 1024) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": ua})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read(max_bytes)
    except Exception:
        return None


def http_get_json(url: str, ua: str = CR_UA, timeout: int = 20) -> dict | list | None:
    raw = http_get(url, ua=ua, timeout=timeout, max_bytes=12 * 1024 * 1024)
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8", errors="ignore"))
    except Exception:
        return None


def crossref_get(params: dict[str, Any]) -> dict[str, Any] | None:
    global _LAST_CR_TS
    params = dict(params)
    params["mailto"] = MAILTO
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        with _CR_LOCK:
            now = time.monotonic()
            wait = 1.05 - (now - _LAST_CR_TS)
            if wait > 0:
                time.sleep(wait)
            _LAST_CR_TS = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": CR_UA})
            with urllib.request.urlopen(req, timeout=28) as r:
                return json.loads(r.read(12 * 1024 * 1024).decode("utf-8", errors="ignore"))
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                backoff = (3, 8, 16, 25)[attempt]
                log(f"[CR] HTTP {e.code} attempt={attempt+1}; sleeping {backoff}s")
                time.sleep(backoff)
            else:
                return None
        except Exception:
            time.sleep(3 * (attempt + 1))
    return None


def _iop_pace() -> None:
    global _LAST_IOP_TS
    with _IOP_LOCK:
        now = time.monotonic()
        wait = 1.8 - (now - _LAST_IOP_TS)
        if wait > 0:
            time.sleep(wait)
        _LAST_IOP_TS = time.monotonic()


def probe_pdf_url(url: str, timeout: int = 11) -> bool:
    url = core.normalize_pdf_url(url)
    if not url or not url.startswith("http") or is_blocked_pdf_host(url):
        return False
    if "iopscience.iop.org" in url.lower():
        _iop_pace()
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": BROWSER_UA, "Accept": "application/pdf,*/*", "Range": "bytes=0-1023"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            chunk = r.read(1024)
            return b"%PDF-" in chunk[:128]
    except Exception:
        return False


def _score_pdf_url(url: str) -> int:
    low = url.lower()
    if "arxiv.org/pdf/" in low:
        return 0
    if "opg.optica.org/" in low or "osapublishing.org/" in low:
        return 1
    if "hal.science/" in low or "hal.archives-ouvertes.fr/" in low:
        return 2
    if "zenodo.org/" in low or "escholarship.org/" in low:
        return 3
    if any(k in low for k in ("pure.", "eprints.", "repository.", "dspace.", "ora.ox.ac.uk", "ethz.ch", "epfl.ch", "kit.edu", "dtu.dk", "ucl.ac.uk", "imperial.ac.uk", "cam.ac.uk", "harvard.edu", "mit.edu", "ugent.be", "kuleuven.be", "utwente.nl", "eur.nl", "unibe.ch", "uzh.ch")):
        return 4
    if "iopscience.iop.org/" in low:
        return 5  # Good, rate-limited at 1.8s
    if "biorxiv.org/" in low or "medrxiv.org/" in low:
        return 6
    return 10


def _landing_to_pdf_candidates(url: str) -> list[str]:
    if not url:
        return []
    out = []
    m = re.match(r"https?://arxiv\.org/abs/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)", url, re.I)
    if m:
        out.append(f"https://arxiv.org/pdf/{m.group(1)}.pdf")
    m2 = re.match(r"https?://(?:www\.)?(biorxiv|medrxiv)\.org/content/(10\.1101/[0-9A-Za-z._\-]+?)(?:v\d+)?(?:\.full(?:\.pdf)?)?$", url, re.I)
    if m2:
        srv, pdoi = m2.group(1).lower(), m2.group(2)
        out.append(f"https://www.{srv}.org/content/{pdoi}v1.full.pdf")
        out.append(f"https://www.{srv}.org/content/{pdoi}.full.pdf")
    return out


def _extract_citation_pdf_from_landing(url: str) -> str:
    if not url or is_blocked_pdf_host(url):
        return ""
    # Only probe lightweight institutional/preprint HTML landing pages
    low = url.lower()
    if any(k in low for k in ("doi.org/", "arxiv.org/", "biorxiv.org/", "medrxiv.org/")):
        return ""
    raw = http_get(url, ua=BROWSER_UA, timeout=9, max_bytes=128 * 1024)
    if not raw:
        return ""
    txt = raw.decode("utf-8", errors="ignore")
    m = re.search(r'<meta[^>]+name=["\']citation_pdf_url["\'][^>]+content=["\']([^"\']+)["\']', txt, re.I)
    if not m:
        m = re.search(r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+name=["\']citation_pdf_url["\']', txt, re.I)
    if m:
        u = urllib.parse.urljoin(url, html.unescape(m.group(1).strip()))
        if not is_blocked_pdf_host(u):
            return u
    return ""


def resolve_pdf_and_hints(cand: dict[str, Any]) -> tuple[str, list[str]]:
    doi = (cand.get("doi") or "").strip()
    pmcid = (cand.get("pmcid") or "").strip()
    is_oa = cand.get("is_oa") == "Y"
    hints = list(cand.get("hint_repos") or [])

    # 1. If OA PMCID exists, pull Europe PMC fullTextXML for hint_repos
    if pmcid and is_oa:
        xml_bytes = http_get(
            f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
            ua=CR_UA,
            timeout=14,
            max_bytes=4 * 1024 * 1024,
        )
        if xml_bytes:
            xml_txt = xml_bytes.decode("utf-8", errors="ignore")
            for hr in extract_hint_repos(xml_txt):
                if hr not in hints:
                    hints.append(hr)

    pdf_cands: list[str] = []
    landing_cands: list[str] = []
    seen_u: set[str] = set()

    def add_u(u: str) -> None:
        if not u:
            return
        u = core.normalize_pdf_url(u.strip())
        if u and u.startswith("http") and not is_blocked_pdf_host(u) and u not in seen_u:
            seen_u.add(u)
            pdf_cands.append(u)

    # Non-blocked direct PDFs from Europe PMC fullTextUrlList
    for u in (cand.get("epmc_pdf_urls") or []):
        add_u(u)

    # Unpaywall API (best_oa_location + all oa_locations)
    is_iop_oa = False
    if doi:
        uw = http_get_json(
            f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi, safe='')}?email={MAILTO}",
            ua=CR_UA,
            timeout=14,
        )
        if isinstance(uw, dict):
            if doi.startswith("10.1088/") and uw.get("is_oa"):
                is_iop_oa = True
            locs = []
            if isinstance(uw.get("best_oa_location"), dict):
                locs.append(uw["best_oa_location"])
            for loc in (uw.get("oa_locations") or []):
                if isinstance(loc, dict):
                    locs.append(loc)
            for loc in locs:
                if loc.get("url_for_pdf"):
                    add_u(str(loc["url_for_pdf"]))
                for k in ("url_for_landing_page", "url"):
                    lu = str(loc.get(k) or "").strip()
                    if lu:
                        for derived in _landing_to_pdf_candidates(lu):
                            add_u(derived)
                        if not loc.get("url_for_pdf") and not is_blocked_pdf_host(lu) and lu not in landing_cands:
                            landing_cands.append(lu)

    # Only try direct IOPScience PDF if Unpaywall confirmed OA (avoids wasting IOP rate budget on closed-access papers!)
    if doi.startswith("10.1088/") and (is_iop_oa or is_oa):
        add_u(f"https://iopscience.iop.org/article/{doi}/pdf")

    pdf_cands.sort(key=_score_pdf_url)
    for u in pdf_cands[:8]:
        if probe_pdf_url(u, timeout=11):
            return u, hints

    # Try up to 2 institutional repository landing pages for citation_pdf_url
    for lu in landing_cands[:2]:
        cpdf = _extract_citation_pdf_from_landing(lu)
        if cpdf and probe_pdf_url(cpdf, timeout=11):
            return cpdf, hints

    # Fallback: api.biorxiv.org/pubs/{biorxiv,medrxiv}/{doi}
    if doi:
        for srv in ("biorxiv", "medrxiv"):
            bd = http_get_json(f"https://api.biorxiv.org/pubs/{srv}/{urllib.parse.quote(doi, safe='/')}", ua=CR_UA, timeout=10)
            col = bd.get("collection") if isinstance(bd, dict) else None
            if col and isinstance(col, list):
                pdoi = (col[0].get("biorxiv_doi") or "").strip()
                if pdoi:
                    for cand_u in (
                        f"https://www.{srv}.org/content/{pdoi}v2.full.pdf",
                        f"https://www.{srv}.org/content/{pdoi}v1.full.pdf",
                        f"https://www.{srv}.org/content/{pdoi}.full.pdf",
                    ):
                        if probe_pdf_url(cand_u, timeout=11):
                            return cand_u, hints

    return "", hints


# ---------------------------------------------------------------------------
# Channel A: Crossref Targeted 3-Theme + rPPG Queries
# (name, issn_or_None, type_or_None, container_q_or_None, expected_venue_or_None, query, rows)
# ---------------------------------------------------------------------------
CROSSREF_QUERIES: list[tuple[str, str | None, str | None, str | None, str | None, str, int]] = [
    # --- T08_BSWS + rPPG ---
    ("CR_IMWUT_wear1", "2474-9567", "journal-article", None, "UbiComp/IMWUT", "wearable PPG ECG EEG vital sleep rPPG respiration heart blood pressure sensing earable smartwatch", 200),
    ("CR_IMWUT_wear2", "2474-9567", "journal-article", None, "UbiComp/IMWUT", "photoplethysmography IMU sEMG EMG gait acoustic radar mmWave contactless vital monitoring", 200),
    ("CR_TMC_health", "1536-1233", "journal-article", None, "IEEE TMC", "wearable PPG ECG vital sign respiration rPPG blood pressure sleep health sensing radar mmWave acoustic earable", 200),
    ("CR_JBHI_rPPG_wear", "2168-2194", "journal-article", None, "IEEE JBHI", "rPPG photoplethysmography wearable PPG cuffless blood pressure smartwatch earable sEMG contactless vital", 200),
    ("CR_TBME_rPPG_wear", "0018-9294", "journal-article", None, "IEEE TBME", "rPPG photoplethysmography wearable PPG cuffless blood pressure contactless sEMG earable ballistocardiography", 200),
    ("CR_TIP_rPPG", "1057-7149", "journal-article", None, "IEEE TIP", "rPPG photoplethysmography heart rate pulse physiological", 120),
    ("CR_TPAMI_rPPG", "0162-8828", "journal-article", None, "IEEE TPAMI", "rPPG photoplethysmography heart rate pulse physiological", 120),
    ("CR_AAAI_rPPG_wear", "2374-3468", None, None, "AAAI", "rPPG photoplethysmography wearable PPG cuffless vital sign contactless heart rate sleep", 150),
    ("CR_MobiCom_health", None, "proceedings-article", "Mobile Computing and Networking", "MobiCom", "wearable PPG ECG vital respiration heart sleep health sensing radar acoustic earable", 150),
    ("CR_MobiSys_health", None, "proceedings-article", "Mobile Systems, Applications, and Services", "MobiSys", "wearable PPG ECG vital respiration heart sleep health sensing earable acoustic", 150),
    ("CR_SenSys_health", None, "proceedings-article", "Embedded Networked Sensor Systems", "SenSys", "wearable PPG ECG vital respiration heart sleep health sensing radar acoustic", 150),
    ("CR_CVPR_rPPG", None, "proceedings-article", "Computer Vision and Pattern Recognition", "CVPR", "rPPG photoplethysmography heart rate physiological vital", 120),
    ("CR_ICCV_rPPG", None, "proceedings-article", "International Conference on Computer Vision", "ICCV", "rPPG photoplethysmography heart rate physiological vital", 120),
    ("CR_ACMMM_rPPG", None, "proceedings-article", "ACM International Conference on Multimedia", "ACM MM", "rPPG photoplethysmography heart rate physiological vital", 120),
    ("CR_npjDM_wear", "2398-6352", "journal-article", None, "npj Digital Medicine", "wearable smartwatch PPG cuffless blood pressure rPPG earable contactless vital sleep apnea", 200),
    ("CR_TNSRE_sEMG_wear", "1534-4320", "journal-article", None, "IEEE TNSRE", "wearable sEMG surface electromyography myoelectric IMU gait sensor", 150),

    # --- T10_TDST ---
    ("CR_PMB_TDST1", "0031-9155", "journal-article", None, "Physics in Medicine & Biology", "radiotherapy IMRT VMAT proton therapy brachytherapy dose optimization fluence treatment planning", 200),
    ("CR_PMB_TDST2", "0031-9155", "journal-article", None, "Physics in Medicine & Biology", "dosimetry FLASH radiotherapy Monte Carlo dose HIFU focused ultrasound thermal ablation", 200),
    ("CR_MedPhys_TDST1", "0094-2405", "journal-article", None, "Medical Physics", "radiotherapy IMRT VMAT proton therapy brachytherapy dose optimization fluence treatment planning", 200),
    ("CR_MedPhys_TDST2", "0094-2405", "journal-article", None, "Medical Physics", "dosimetry FLASH radiotherapy adaptive radiotherapy HIFU focused ultrasound thermal ablation", 200),
    ("CR_TBME_TDST", "0018-9294", "journal-article", None, "IEEE TBME", "artificial pancreas insulin glucose control closed-loop anesthesia propofol vasopressor ablation HIFU radiotherapy", 200),
    ("CR_JBHI_TDST", "2168-2194", "journal-article", None, "IEEE JBHI", "insulin glucose control artificial pancreas radiotherapy dose optimization anesthesia vasopressor ablation", 150),
    ("CR_NatBME_3th", "2157-846X", "journal-article", None, "Nature Biomedical Engineering", "radiotherapy insulin glucose closed-loop ablation HIFU microfluidic diagnostic wearable hemodynamic", 150),
    ("CR_SciTranslMed_3th", "1946-6234", "journal-article", None, "Science Translational Medicine", "radiotherapy insulin closed-loop ablation focused ultrasound microfluidic hemodynamic wearable", 120),
    ("CR_MICCAI_TDST", None, "book-chapter", "Medical Image Computing and Computer Assisted Intervention", "MICCAI", "radiotherapy dose IMRT VMAT proton brachytherapy ablation HIFU treatment planning", 150),
    ("CR_AAAI_TDST_CPS", "2374-3468", None, None, "AAAI", "radiotherapy dose optimization insulin glucose hemodynamic blood flow cardiac electrophysiology", 150),

    # --- T06_CPS ---
    ("CR_CMAME_CPS", "0045-7825", "journal-article", None, "CMAME", "hemodynamics blood flow cardiac aorta coronary arterial pulmonary lung vascular electrophysiology", 150),
    ("CR_ABME_CPS", "0090-6964", "journal-article", None, "Annals of Biomedical Engineering", "hemodynamics blood flow wall shear stress coronary aortic FFR cardiac electrophysiology pulmonary respiratory", 200),
    ("CR_BMMB_CPS", "1617-7959", "journal-article", None, "Biomechanics and Modeling in Mechanobiology", "cardiac myocardial arterial aortic hemodynamic blood flow pulmonary valve electrophysiology", 200),
    ("CR_JBiomech_CPS", "0021-9290", "journal-article", None, "Journal of Biomechanics", "hemodynamics blood flow arterial aortic coronary cardiac pulmonary respiratory wall shear stress", 150),
    ("CR_TBME_CPS", "0018-9294", "journal-article", None, "IEEE TBME", "hemodynamics blood flow cardiac electrophysiology arrhythmia ECGI myocardial respiratory pulmonary ventilator", 200),
    ("CR_PMB_CPS", "0031-9155", "journal-article", None, "Physics in Medicine & Biology", "hemodynamics blood flow cardiac electrophysiology ECGI pulmonary ventilation respiratory lung mechanics", 150),
    ("CR_NatComm_CPS", "2041-1723", "journal-article", None, "Nature Communications", "hemodynamics blood flow wall shear stress fractional flow reserve cardiac electrophysiology respiratory mechanics airway CFD", 200),
    ("CR_MICCAI_CPS", None, "book-chapter", "Medical Image Computing and Computer Assisted Intervention", "MICCAI", "hemodynamics blood flow fractional flow reserve FFR wall shear stress cardiac electrophysiology ECGI", 150),
]


def _extract_crossref_year(item: dict[str, Any]) -> int:
    # Prefer official issued/published-print/published year strictly in (2025, 2026)
    for field in ("published-print", "published", "issued", "published-online"):
        dp = (item.get(field) or {}).get("date-parts")
        if dp and dp[0] and dp[0][0]:
            try:
                y = int(dp[0][0])
                if y in (2025, 2026):
                    return y
            except Exception:
                pass
    return 0


def discover_channel_a_crossref() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    log("=== [CHANNEL A] Crossref Targeted 3-Theme + rPPG Discovery ===")
    by_key: dict[str, dict[str, Any]] = {}
    seen_nt: set[str] = set()
    stats: dict[str, Any] = {"raw_scanned": 0, "matched": 0, "queries": {}}

    for qname, issn, typ, ct_q, exp_v, qstr, rows in CROSSREF_QUERIES:
        flt = ["from-pub-date:2025-01-01", "until-pub-date:2026-12-31"]
        if issn:
            flt.append(f"issn:{issn}")
        if typ:
            flt.append(f"type:{typ}")
        params: dict[str, Any] = {
            "filter": ",".join(flt),
            "query": qstr,
            "rows": rows,
            "select": "DOI,title,abstract,published,published-print,published-online,issued,container-title,ISSN,type",
        }
        if ct_q:
            params["query.container-title"] = ct_q

        resp = crossref_get(params)
        items = ((resp or {}).get("message") or {}).get("items") or []
        tot = int(((resp or {}).get("message") or {}).get("total-results") or 0)
        stats["raw_scanned"] += len(items)
        kept = 0

        for it in items:
            pub_year = _extract_crossref_year(it)
            if pub_year not in (2025, 2026):
                continue
            doi = (it.get("DOI") or "").strip().lower()
            # Reject clearly pre-2025 DOI year stamps like .2023. / .2024. unless issued in 2025? Better safe: reject <=2024 in DOI stamp!
            if re.search(r"[./]20(?:1\d|2[0-4])[./]", doi):
                continue
            venue = map_crossref_venue(it, expected_venue=exp_v)
            if not venue or venue not in core.VENUE_TIERS:
                continue
            raw_t = (it.get("title") or [""])[0]
            title = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", str(raw_t))).split()).rstrip(".")
            if not title or len(title) < 14 or core.REJECT_TITLE_RE.search(title):
                continue
            raw_abs = str(it.get("abstract") or "")
            abstract = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", raw_abs)).split())

            theme, is_rppg = classify_strict_3theme(title, abstract)
            if theme not in ("T06_CPS", "T10_TDST", "T08_BSWS"):
                continue

            if venue not in core.PURE_BME_VENUES:
                if not core.BME_BROAD_FILTER_RE.search(title + " " + abstract):
                    continue

            nt = core.norm_title(title)
            key = doi or nt
            if key in by_key or nt in seen_nt:
                continue
            seen_nt.add(nt)

            by_key[key] = {
                "title": title,
                "venue": venue,
                "venue_tier": core.VENUE_TIERS[venue],
                "pub_year": pub_year,
                "doi": doi,
                "pmcid": "",
                "is_oa": "",
                "abstract": abstract[:1800],
                "hint_repos": extract_hint_repos(abstract),
                "epmc_pdf_urls": [],
                "hint_theme": theme,
                "is_rppg": is_rppg,
                "subchannel": qname,
            }
            kept += 1

        stats["queries"][qname] = {"total_results": tot, "scanned": len(items), "matched_new": kept}
        log(f"[CHANNEL A] {qname:<22} tot={tot:>6} scanned={len(items):>3} matched_new={kept:>3} | cum={len(by_key)}")

    cands = list(by_key.values())
    stats["matched"] = len(cands)
    log(
        f"[CHANNEL A DONE] raw={stats['raw_scanned']} unique_matched={len(cands)} "
        f"| themes={dict(Counter(c['hint_theme'] for c in cands))} | rppg={sum(1 for c in cands if c['is_rppg'])}"
    )
    return cands, stats


# ---------------------------------------------------------------------------
# Channel B: Europe PMC Precision Non-GH-Restricted & Strict-Phrase Sweeps
# ---------------------------------------------------------------------------
EPMC_WAVE3_QUERIES: list[tuple[str, str, int]] = [
    # 1. PMB (direct IOP OA!) without requiring github.com in EPMC text
    ("EPMC3_PMB_TDST_CPS", 'JOURNAL:"Physics in medicine and biology" AND (PUB_YEAR:2025 OR PUB_YEAR:2026) AND (radiotherapy OR IMRT OR VMAT OR proton OR brachytherapy OR dosimetry OR "dose optimization" OR "dose prediction" OR HIFU OR ablation OR hemodynamic OR "blood flow" OR electrophysiology OR ECGI OR pulmonary OR respiratory)', 500),
    # 2. Medical Physics without requiring github.com in EPMC text
    ("EPMC3_MedPhys_TDST", 'JOURNAL:"Medical physics" AND (PUB_YEAR:2025 OR PUB_YEAR:2026) AND (radiotherapy OR IMRT OR VMAT OR proton OR brachytherapy OR dosimetry OR "dose optimization" OR "dose prediction" OR "treatment planning" OR HIFU OR ablation OR FLASH)', 500),
    # 3. rPPG across ALL Europe PMC journals (filtered to whitelist in Python!)
    ("EPMC3_rPPG_All", '(rPPG OR "remote photoplethysmography" OR "imaging photoplethysmography") AND (PUB_YEAR:2025 OR PUB_YEAR:2026)', 500),
    # 4. Wearable / Cuffless / sEMG / Earable / Contactless across core BME journals (non-GH restricted)
    ("EPMC3_Wearable_Core", '(JOURNAL:"IEEE transactions on bio-medical engineering" OR JOURNAL:"IEEE journal of biomedical and health informatics" OR JOURNAL:"NPJ digital medicine" OR JOURNAL:"Nature biomedical engineering" OR JOURNAL:"Journal of neural engineering" OR ISSN:"1534-4320") AND (PUB_YEAR:2025 OR PUB_YEAR:2026) AND (rPPG OR "remote photoplethysmography" OR "cuffless blood pressure" OR "wearable PPG" OR smartwatch OR earable OR sEMG OR "surface electromyography" OR "contactless vital" OR ballistocardiography OR seismocardiography OR "wearable sensor" OR "wrist PPG" OR mmWave)', 500),
    # 5. T06_CPS Cardiopulmonary CFD/Hemodynamics/EP across core BME journals (non-GH restricted)
    ("EPMC3_CPS_Core", '(JOURNAL:"Annals of biomedical engineering" OR JOURNAL:"Biomechanics and modeling in mechanobiology" OR JOURNAL:"Journal of biomechanics" OR JOURNAL:"IEEE transactions on bio-medical engineering" OR JOURNAL:"Medical image analysis" OR JOURNAL:"IEEE transactions on medical imaging" OR JOURNAL:"Computer methods in applied mechanics and engineering") AND (PUB_YEAR:2025 OR PUB_YEAR:2026) AND (hemodynamics OR hemodynamic OR "blood flow" OR "wall shear stress" OR "fractional flow reserve" OR "cardiac electrophysiology" OR ECGI OR "electrocardiographic imaging" OR "airway CFD" OR "pulmonary mechanics" OR "respiratory mechanics" OR "fluid-structure interaction" OR SimVascular OR openCARP)', 500),
    # 6. T10_TDST Closed-loop therapy / Radiotherapy / Ablation across core BME journals (non-GH restricted)
    ("EPMC3_TDST_Core", '(JOURNAL:"IEEE transactions on bio-medical engineering" OR JOURNAL:"IEEE journal of biomedical and health informatics" OR JOURNAL:"NPJ digital medicine" OR JOURNAL:"Nature biomedical engineering" OR JOURNAL:"Science translational medicine" OR JOURNAL:"Medical image analysis" OR JOURNAL:"IEEE transactions on medical imaging") AND (PUB_YEAR:2025 OR PUB_YEAR:2026) AND (radiotherapy OR IMRT OR VMAT OR "proton therapy" OR brachytherapy OR "dose optimization" OR "dose prediction" OR "artificial pancreas" OR "automated insulin" OR "closed-loop glucose" OR "glycemic control" OR "closed-loop anesthesia" OR propofol OR vasopressor OR HIFU OR "focused ultrasound" OR "thermal ablation" OR "radiofrequency ablation")', 500),
    # 7. Strict-phrase NatComm / SciAdv / PNAS github.com sweep (goes deeper than Wave-2's 500-cap!)
    ("EPMC3_CNSBroad_Strict", '(JOURNAL:"Nature communications" OR JOURNAL:"Science advances" OR JOURNAL:"Proceedings of the National Academy of Sciences of the United States of America") AND ("github.com" OR "gitlab.com") AND (PUB_YEAR:2025 OR PUB_YEAR:2026) AND ("wall shear stress" OR "fractional flow reserve" OR "cardiac electrophysiology" OR "airway CFD" OR "pulmonary mechanics" OR "respiratory mechanics" OR "IMRT" OR "VMAT" OR "proton therapy" OR "dose optimization" OR "artificial pancreas" OR "closed-loop insulin" OR "closed-loop anesthesia" OR "focused ultrasound" OR "thermal ablation" OR "rPPG" OR "remote photoplethysmography" OR "cuffless blood pressure" OR "wearable PPG" OR "smartwatch" OR "earable" OR "contactless vital" OR "ballistocardiography" OR "sEMG")', 500),
]


def query_epmc_paginated(query: str, max_items: int) -> tuple[int, list[dict[str, Any]]]:
    out: list[dict[str, Any]] = []
    cursor = "*"
    total_hits = 0
    while len(out) < max_items:
        ps = min(250, max_items - len(out))
        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode({
            "query": query,
            "format": "json",
            "resultType": "core",
            "pageSize": ps,
            "cursorMark": cursor,
        })
        data = None
        for attempt in range(3):
            data = http_get_json(url, ua=CR_UA, timeout=28)
            if isinstance(data, dict):
                break
            time.sleep(2 * (attempt + 1))
        if not isinstance(data, dict):
            break
        if total_hits == 0:
            total_hits = int(data.get("hitCount") or 0)
        res = (data.get("resultList") or {}).get("result") or []
        if not res:
            break
        out.extend(res)
        nxt = data.get("nextCursorMark")
        if not nxt or nxt == cursor:
            break
        cursor = nxt
        time.sleep(0.2)
    return total_hits, out


def discover_channel_b_epmc() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    log("=== [CHANNEL B] Europe PMC Precision 3-Theme + rPPG Discovery ===")
    by_key: dict[str, dict[str, Any]] = {}
    seen_nt: set[str] = set()
    stats: dict[str, Any] = {"raw_scanned": 0, "matched": 0, "queries": {}}

    for qname, qstr, max_items in EPMC_WAVE3_QUERIES:
        tot, rows = query_epmc_paginated(qstr, max_items=max_items)
        stats["raw_scanned"] += len(rows)
        kept = 0
        for r in rows:
            try:
                pub_year = int(r.get("pubYear") or 0)
            except Exception:
                continue
            if pub_year not in (2025, 2026):
                continue
            venue = map_epmc_venue(r)
            if not venue or venue not in core.VENUE_TIERS:
                continue
            ptypes = [str(p).lower() for p in ((r.get("pubTypeList") or {}).get("pubType") or [])]
            if any(p in ("review", "systematic review", "editorial", "letter", "comment", "erratum", "published erratum", "retraction", "news") for p in ptypes):
                continue
            title = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", str(r.get("title") or ""))).split()).rstrip(".")
            if not title or len(title) < 14 or core.REJECT_TITLE_RE.search(title):
                continue
            abstract = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", str(r.get("abstractText") or ""))).split())

            theme, is_rppg = classify_strict_3theme(title, abstract)
            if theme not in ("T06_CPS", "T10_TDST", "T08_BSWS"):
                continue

            if venue not in core.PURE_BME_VENUES:
                if not core.BME_BROAD_FILTER_RE.search(title + " " + abstract):
                    continue

            doi = (r.get("doi") or "").strip().lower()
            pmcid = (r.get("pmcid") or "").strip()
            nt = core.norm_title(title)
            key = doi or pmcid or nt
            if key in by_key or nt in seen_nt:
                continue
            seen_nt.add(nt)

            epmc_pdfs = []
            for ft in ((r.get("fullTextUrlList") or {}).get("fullTextUrl") or []):
                if isinstance(ft, dict) and str(ft.get("documentStyle") or "").lower() == "pdf":
                    u = (ft.get("url") or "").strip()
                    if u and not is_blocked_pdf_host(u):
                        epmc_pdfs.append(u)

            by_key[key] = {
                "title": title,
                "venue": venue,
                "venue_tier": core.VENUE_TIERS[venue],
                "pub_year": pub_year,
                "doi": doi,
                "pmcid": pmcid,
                "is_oa": str(r.get("isOpenAccess") or ""),
                "abstract": abstract[:1800],
                "hint_repos": extract_hint_repos(abstract),
                "epmc_pdf_urls": epmc_pdfs,
                "hint_theme": theme,
                "is_rppg": is_rppg,
                "subchannel": qname,
            }
            kept += 1

        stats["queries"][qname] = {"hitCount": tot, "scanned": len(rows), "matched_new": kept}
        log(f"[CHANNEL B] {qname:<24} hitCount={tot:>5} scanned={len(rows):>4} matched_new={kept:>4} | cum={len(by_key)}")

    cands = list(by_key.values())
    stats["matched"] = len(cands)
    log(
        f"[CHANNEL B DONE] raw={stats['raw_scanned']} unique_matched={len(cands)} "
        f"| themes={dict(Counter(c['hint_theme'] for c in cands))} | rppg={sum(1 for c in cands if c['is_rppg'])}"
    )
    return cands, stats


# ---------------------------------------------------------------------------
# 16-Thread Parallel Resolution & Verification
# ---------------------------------------------------------------------------
def compute_wave3_snapshot() -> dict[str, Any]:
    rows, mine = [], []
    if core.VERIFIED_JSONL.exists():
        for ln in core.VERIFIED_JSONL.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                rows.append(r)
                if r.get("source_channel") == SOURCE_CHANNEL:
                    mine.append(r)
            except Exception:
                pass
    rppg_cnt = sum(1 for r in mine if RPPG_RE.search((r.get("title") or "") + " " + (r.get("abstract_snippet") or "")))
    return {
        "global_verified_pool_total": len(rows),
        "wave3_total_verified": len(mine),
        "wave3_rppg_verified": rppg_cnt,
        "wave3_by_year": dict(sorted(Counter(str(r.get("pub_year")) for r in mine).items())),
        "wave3_by_tier": dict(Counter(r.get("venue_tier", "") for r in mine).most_common()),
        "wave3_by_venue": dict(Counter(r.get("venue", "") for r in mine).most_common()),
        "wave3_by_hint_theme": dict(Counter(r.get("hint_theme") or "UNSET" for r in mine).most_common()),
    }


def write_summary(disc: dict[str, Any], ver: dict[str, Any], elapsed_s: float, status: str) -> None:
    summary = {
        "worker": "worker_wave3_3themes_booster",
        "source_channel": SOURCE_CHANNEL,
        "status": status,
        "updated_utc": core.utc_now(),
        "elapsed_seconds": round(elapsed_s, 1),
        "discovery": disc,
        "verification": ver,
        "cumulative_pool_snapshot": compute_wave3_snapshot(),
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SUMMARY_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(SUMMARY_PATH)


def verify_all(
    cands: list[dict[str, Any]],
    disc_stats: dict[str, Any],
    t0: float,
    max_workers: int = 16,
) -> dict[str, Any]:
    global _LAST_DEDUP_REFRESH_TS

    r0, t0_set, d0 = core.load_dedup_state()
    shared_repos = set(r0)
    shared_titles = set(t0_set)
    shared_dois = set(d0)
    _LAST_DEDUP_REFRESH_TS = time.monotonic()

    in_flight: set[str] = set()
    vstats: dict[str, Any] = {
        "attempted": 0,
        "skipped_existing": 0,
        "no_downloadable_pdf": 0,
        "verified_new": 0,
        "verified_rppg": 0,
        "failed_after_pdf": 0,
        "by_subchannel": Counter(),
        "by_venue": Counter(),
        "by_year": Counter(),
        "by_tier": Counter(),
        "by_hint_theme": Counter(),
    }
    slock = threading.Lock()
    total = len(cands)

    def maybe_refresh_dedup() -> None:
        global _LAST_DEDUP_REFRESH_TS
        if time.monotonic() - _LAST_DEDUP_REFRESH_TS < 12.0:
            return
        with _DEDUP_LOCK:
            if time.monotonic() - _LAST_DEDUP_REFRESH_TS < 12.0:
                return
            r2, t2, d2 = core.load_dedup_state()
            shared_repos.update(r2)
            shared_titles.update(t2)
            shared_dois.update(d2)
            _LAST_DEDUP_REFRESH_TS = time.monotonic()

    def _snapshot(vs: dict[str, Any]) -> dict[str, Any]:
        return {
            "attempted": vs["attempted"],
            "skipped_existing": vs["skipped_existing"],
            "no_downloadable_pdf": vs["no_downloadable_pdf"],
            "verified_new": vs["verified_new"],
            "verified_rppg": vs["verified_rppg"],
            "failed_after_pdf": vs["failed_after_pdf"],
            "by_subchannel": dict(vs["by_subchannel"].most_common()),
            "by_venue": dict(vs["by_venue"].most_common()),
            "by_year": dict(sorted(vs["by_year"].items())),
            "by_tier": dict(vs["by_tier"].most_common()),
            "by_hint_theme": dict(vs["by_hint_theme"].most_common()),
        }

    def _emit_progress(done: int) -> None:
        log(
            f"[PROGRESS] {done}/{total} | verified={vstats['verified_new']} (rppg={vstats['verified_rppg']}) "
            f"| skipped={vstats['skipped_existing']} | no_pdf={vstats['no_downloadable_pdf']} "
            f"| failed_after_pdf={vstats['failed_after_pdf']} | themes={dict(vstats['by_hint_theme'])}"
        )
        if done % 100 == 0 or done == total:
            write_summary(disc_stats, _snapshot(vstats), time.monotonic() - t0, status="running")

    def run_one(cand: dict[str, Any]) -> None:
        maybe_refresh_dedup()
        nt = core.norm_title(cand["title"])
        doi = (cand.get("doi") or "").strip().lower()
        slug = core.make_slug(cand["venue"], int(cand["pub_year"]), cand["title"])

        with _DEDUP_LOCK:
            if nt in shared_titles or (doi and doi in shared_dois) or slug in in_flight or (core.PREFETCH_ROOT / slug).exists():
                with slock:
                    vstats["skipped_existing"] += 1
                    done = vstats["attempted"] + vstats["skipped_existing"]
                    if done % 50 == 0 or done == total:
                        _emit_progress(done)
                return
            in_flight.add(slug)
            local_repos = set(shared_repos)
            local_titles = set(shared_titles)

        try:
            pdf_url, hints = resolve_pdf_and_hints(cand)
            if not pdf_url:
                with slock:
                    vstats["attempted"] += 1
                    vstats["no_downloadable_pdf"] += 1
                    done = vstats["attempted"] + vstats["skipped_existing"]
                    if done % 50 == 0 or done == total:
                        _emit_progress(done)
                return

            # Pace IOP downloads too before core.verify_and_store_seed downloads full PDF
            if "iopscience.iop.org" in pdf_url.lower():
                _iop_pace()

            vcand = {
                "title": cand["title"],
                "venue": cand["venue"],
                "pub_year": int(cand["pub_year"]),
                "pdf_url": pdf_url,
                "doi": doi,
                "abstract": cand.get("abstract") or "",
                "hint_repos": hints,
                "hint_theme": cand.get("hint_theme") or "",
            }
            rec = core.verify_and_store_seed(
                cand=vcand,
                source_channel=SOURCE_CHANNEL,
                local_seen_repos=local_repos,
                local_seen_titles=local_titles,
                min_pages=5,
            )

            with slock:
                vstats["attempted"] += 1
                if rec:
                    vstats["verified_new"] += 1
                    if cand.get("is_rppg") or RPPG_RE.search(rec["title"] + " " + rec.get("abstract_snippet", "")):
                        vstats["verified_rppg"] += 1
                    vstats["by_subchannel"][cand.get("subchannel") or "unknown"] += 1
                    vstats["by_venue"][rec["venue"]] += 1
                    vstats["by_year"][str(rec["pub_year"])] += 1
                    vstats["by_tier"][rec["venue_tier"]] += 1
                    vstats["by_hint_theme"][rec.get("hint_theme") or "UNSET"] += 1
                    with _DEDUP_LOCK:
                        shared_repos.add(core.norm_repo(rec["repo_url"]))
                        shared_titles.add(nt)
                        if doi:
                            shared_dois.add(doi)
                    tag_r = " [rPPG]" if cand.get("is_rppg") else ""
                    log(
                        f"[VERIFIED #{vstats['verified_new']}] [{rec['pub_year']}] {rec['venue']} "
                        f"({rec['hint_theme']}{tag_r}) [{cand.get('subchannel')}] | {rec['repo_url']} | {rec['title'][:68]}"
                    )
                else:
                    vstats["failed_after_pdf"] += 1

                done = vstats["attempted"] + vstats["skipped_existing"]
                if done % 50 == 0 or done == total:
                    _emit_progress(done)
        except Exception as e:
            with slock:
                vstats["attempted"] += 1
                vstats["failed_after_pdf"] += 1
            log(f"[ERR] {cand.get('title','')[:50]}: {type(e).__name__}: {e}")
        finally:
            with _DEDUP_LOCK:
                in_flight.discard(slug)

    log(f"[VERIFY START] total_cands={total} max_workers={max_workers} pre_existing_pool={len(shared_titles)}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(run_one, c) for c in cands]
        for f in concurrent.futures.as_completed(futs):
            try:
                f.result()
            except Exception as e:
                log(f"[FUT ERR] {e}")

    return _snapshot(vstats)


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave-3 3-Theme + rPPG Precision Booster")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.monotonic()
    log("=== Starting Wave-3 Precision Booster (T06_CPS, T10_TDST, T08_BSWS + rPPG) ===")

    cr_cands, a_stats = discover_channel_a_crossref()
    epmc_cands, b_stats = discover_channel_b_epmc()

    # Merge & deduplicate (keep richest metadata: prefer EPMC record if same DOI/title so pmcid + is_oa + abstract are kept!)
    merged: dict[str, dict[str, Any]] = {}
    seen_nt: dict[str, str] = {}
    for c in epmc_cands + cr_cands:
        nt = core.norm_title(c["title"])
        doi = (c.get("doi") or "").strip().lower()
        key = doi or nt
        if key in merged or nt in seen_nt:
            existing = merged.get(key) or merged.get(seen_nt[nt])
            if existing:
                if not existing.get("abstract") and c.get("abstract"):
                    existing["abstract"] = c["abstract"]
                if c.get("is_rppg"):
                    existing["is_rppg"] = True
                for hr in (c.get("hint_repos") or []):
                    if hr not in existing["hint_repos"]:
                        existing["hint_repos"].append(hr)
            continue
        merged[key] = c
        seen_nt[nt] = key

    all_cands = list(merged.values())
    # Prioritize rPPG & explicit hint_repos & OA/IOP first, then interleave T06_CPS / T10_TDST / T08_BSWS
    all_cands.sort(key=lambda c: (
        0 if c.get("is_rppg") else 1,
        0 if c.get("hint_repos") else 1,
        0 if (c.get("is_oa") == "Y" or (c.get("doi") or "").startswith("10.1088/")) else 1,
        0 if c["pub_year"] == 2026 else 1,
        c["hint_theme"],
        c["title"],
    ))

    disc_stats = {
        "channel_a_crossref": a_stats,
        "channel_b_epmc": b_stats,
        "combined_unique_candidates": len(all_cands),
        "combined_by_hint_theme": dict(Counter(c["hint_theme"] for c in all_cands)),
        "combined_rppg_candidates": sum(1 for c in all_cands if c.get("is_rppg")),
    }
    log(
        f"[COMBINED] unique={len(all_cands)} | themes={disc_stats['combined_by_hint_theme']} "
        f"| rppg={disc_stats['combined_rppg_candidates']}"
    )

    CANDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CANDS_PATH.open("w", encoding="utf-8") as fp:
        for c in all_cands:
            fp.write(json.dumps(c, ensure_ascii=False) + "\n")

    write_summary(disc_stats, {"verified_new": 0, "status": "verifying"}, time.monotonic() - t0, status="verifying")
    vstats = verify_all(all_cands, disc_stats, t0, max_workers=args.workers)
    elapsed = time.monotonic() - t0
    write_summary(disc_stats, vstats, elapsed, status="completed")
    log(
        f"=== WAVE-3 FINISHED in {elapsed:.1f}s | verified_new={vstats['verified_new']} "
        f"(rppg={vstats['verified_rppg']}) | themes={vstats['by_hint_theme']} | years={vstats['by_year']} ==="
    )


if __name__ == "__main__":
    main()
