#!/usr/bin/env python3
"""Wave-2 BME Harvester: Europe PMC + Unpaywall/bioRxiv + Direct OA 2025-2026 Proceedings.

ZERO OpenAlex, ZERO export.arxiv.org API calls!
Targeted at flooding the 4 lagging IEEE EMBC 2025 themes (+ Tier 1 CNS):
  - T06_CPS (Cardiopulmonary Systems & Physiology-based Engineering)
  - T09_BRB (Robotics, Biomechanics, Assistive & Augmentative Technologies)
  - T10_TDST (Therapeutic & Diagnostic Technologies)
  - T08_BSWS (Wearable Biomedical Sensors, Ubiquitous Computing & HMI)

Channels:
  A. Europe PMC REST API ("github.com" OR "gitlab.com") + (PUB_YEAR:2025 OR PUB_YEAR:2026)
     -> EPMC fullTextXML hint-repo extraction
     -> Downloadable %PDF- URL resolution via IOPScience direct PDF, Unpaywall
        (arXiv/institutional repos/non-403 mirrors), api.biorxiv.org/pubs/{biorxiv,medrxiv},
        and non-blocked Europe PMC fullTextUrlList PDFs.
  B. Direct Open-Access 2025-2026 Conference Proceedings HTML -> Direct PDFs:
     - RSS 2025 (rss21) & RSS 2026 (rss22)
     - PMLR: CoRL 2025 (v305), MIDL 2025 (v301), MIDL 2026 (v315),
             ICML 2025 (v267), ICML 2026 (v306)
     - NeurIPS 2025 Main Conference + Datasets & Benchmarks (vol38-main-conference)

Writes verified seeds atomically via bme_harvest_core.verify_and_store_seed
with 16 concurrent threads, and saves summary to:
  /data/shared/benchmarks/bme-bench/logs/worker_wave2_epmc_proc_summary.json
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
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, "/data/shared/benchmarks/bme-bench/scripts")
import bme_harvest_core as core

SOURCE_CHANNEL = "wave2_epmc_proc"
LOG_PATH = core.LOGS_DIR / "worker_wave2_epmc_proc.log"
CANDS_PATH = core.LOGS_DIR / "worker_wave2_epmc_proc_candidates.jsonl"
SUMMARY_PATH = core.LOGS_DIR / "worker_wave2_epmc_proc_summary.json"

UA = "Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36"
UNPAYWALL_EMAIL = "bmebench@example.org"

_LOG_LOCK = threading.Lock()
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
# Strict Europe PMC Journal Title & ISSN -> Canonical core.VENUE_TIERS Map
# ---------------------------------------------------------------------------
EPMC_TITLE_TO_VENUE: dict[str, str] = {
    # Tier 1 CNS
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
    "proc natl acad sci u s a": "PNAS",
    # Tier 2 BME Journals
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
    "ieee transactions on robotics : a publication of the ieee robotics and automation society": "IEEE T-RO",
    "international journal of robotics research": "IJRR",
    "the international journal of robotics research": "IJRR",
    "ieee transactions on medical robotics and bionics": "IEEE TMRB",
    "bioinformatics (oxford, england)": "Bioinformatics",
    "bioinformatics": "Bioinformatics",
    "genome research": "Genome Research",
    "cell systems": "Cell Systems",
    "nucleic acids research": "Nucleic Acids Research",
    "ieee/acm transactions on computational biology and bioinformatics": "IEEE/ACM TCBB",
    # Tier 3 Journals
    "ieee transactions on pattern analysis and machine intelligence": "IEEE TPAMI",
    "ieee transactions on image processing": "IEEE TIP",
    "ieee transactions on image processing : a publication of the ieee signal processing society": "IEEE TIP",
    "ieee transactions on mobile computing": "IEEE TMC",
    "proceedings of the acm on interactive, mobile, wearable and ubiquitous technologies": "UbiComp/IMWUT",
}

EPMC_ISSN_TO_VENUE: dict[str, str] = {
    # Tier 1 CNS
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
    # Tier 3 Journals
    "0162-8828": "IEEE TPAMI", "1939-3539": "IEEE TPAMI",
    "1057-7149": "IEEE TIP", "1941-0042": "IEEE TIP",
    "1536-1233": "IEEE TMC", "1558-0660": "IEEE TMC",
    "2474-9567": "UbiComp/IMWUT",
}

for _v in set(EPMC_TITLE_TO_VENUE.values()) | set(EPMC_ISSN_TO_VENUE.values()):
    assert _v in core.VENUE_TIERS, f"{_v!r} not in core.VENUE_TIERS"


def map_epmc_venue(rec: dict[str, Any]) -> str | None:
    ji = (rec.get("journalInfo") or {}).get("journal") or {}
    for k in ("issn", "essn"):
        val = (ji.get(k) or "").strip().upper()
        if val in EPMC_ISSN_TO_VENUE:
            return EPMC_ISSN_TO_VENUE[val]
    jtitle = " ".join((ji.get("title") or "").strip().lower().split())
    if jtitle in EPMC_TITLE_TO_VENUE:
        return EPMC_TITLE_TO_VENUE[jtitle]
    return None


# ---------------------------------------------------------------------------
# Lagging-Theme Classifiers (T06_CPS, T09_BRB, T10_TDST, T08_BSWS + T07/T01)
# ---------------------------------------------------------------------------
LAGGING_THEME_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("T06_CPS", re.compile(
        r"\b(hemodynamic|haemodynamic|blood\s+flow|wall\s+shear\s+stress|\bwss\b|fractional\s+flow\s+reserve|\bffr\b|"
        r"coronary\s+(?:cfd|flow|artery\s+model|hemodyn)|aortic\s+(?:aneurysm|dissection|flow|valve|hemodyn|cfd)|"
        r"cardiac\s+(?:electrophysiolog|mechanics|cfd|digital\s+twin|flow|perfusion|simulation|modeling|modelling)|"
        r"arrhythmia\s+(?:simulat|model|mechanis|biophys)|myocardial\s+(?:mechanics|strain|electrophysiolog|ischemia\s+model)|"
        r"ventricular\s+(?:mechanics|flow|electrophysiolog|fibrillation|tachycardia)|atrial\s+fibrillation\s+(?:model|simulat|map)|"
        r"\becgi\b|electrocardiographic\s+imaging|pulmonary\s+(?:mechanics|flow|cfd|ventilation)|airway\s+(?:cfd|flow|mechanics)|"
        r"lung\s+(?:ventilation|mechanics|perfusion\s+model)|respiratory\s+(?:mechanics|flow|control|ventilator)|"
        r"simvascular|opencarp|circadapt|cardiovascular\s+(?:digital\s+twin|cfd|model|simulat|mechanics|fluid)|"
        r"arterial\s+(?:flow|stiffness\s+model|wave|tree)|heart\s+valve\s+(?:fluid|mechanics|simulat)|"
        r"microvascular\s+(?:flow|network|simulat|hemodyn)|cerebral\s+(?:blood\s+flow|hemodyn|aneurysm\s+cfd)|"
        r"4d\s+flow\s+mri|computational\s+fluid\s+dynamics.*(?:arter|aort|coronary|cardiac|heart|lung|airway|vascular))\b",
        re.I,
    )),
    ("T09_BRB", re.compile(
        r"\b(surgical\s+robot|robot[- ]assisted\s+surg|autonomous\s+surg|da\s+vinci|\bdvrk\b|continuum\s+robot|"
        r"concentric[- ]tube|tendon[- ]driven.*(?:surg|catheter|endoscop|rehab|prosthe|exo)|catheter\s+(?:navigat|steer|control|robot)|"
        r"needle\s+(?:steer|insert|robot|guide)|laparoscop\w*\s+robot|robotic\s+(?:sutur|laparoscop|endoscop|catheter|ultrasound|biopsy|retract|palpation|surg)|"
        r"surgical\s+(?:grasping|retraction|suturing|navigation|manipulation|automation|policy|control|imitation|skill)|"
        r"exoskeleton|exosuit|powered\s+(?:prosthe|ankle|knee|orthos)|prosthe(?:sis|tic)\s+(?:hand|arm|leg|foot|knee|ankle|control|myoelectric)|"
        r"orthos(?:is|es)|orthotic|musculoskeletal|opensim|inverse\s+dynamics.*(?:gait|human|joint|limb|muscle)|"
        r"gait\s+(?:biomechan|assist|rehab|exoskeleton|prosthe|kinetics|kinematics)|"
        r"soft[- ]tissue\s+(?:deform|biomechan|finite\s+element|fem\b|simulat|model)|tissue\s+deformation|"
        r"biomechanic|mechanobiolog|finite\s+element.*(?:bone|spine|knee|hip|cartilage|tendon|ligament|artery|tissue|skull|brain\s+injury|stent|implant)|"
        r"rehabilitation\s+robot|assistive\s+(?:robot|exoskeleton|walking|mobility|limb)|powered\s+wheelchair|"
        r"upper[- ]limb\s+(?:rehab|exo|prosthe)|lower[- ]limb\s+(?:rehab|exo|prosthe)|myoelectric\s+(?:prosthe|control))\b",
        re.I,
    )),
    ("T10_TDST", re.compile(
        r"\b(radiotherap|radiation\s+therapy|\bimrt\b|\bvmat\b|proton\s+therapy|brachytherap|flash\s+radiotherap|"
        r"fluence\s+map|dose\s+(?:optimiz|predict|calculat|distribut|planning|volume\s+histogram|deposition|reconstruction)|"
        r"treatment\s+planning.*(?:radiat|radiotherap|proton|dose|beam|ablation|hifu)|"
        r"\bdvh\b|dosimetr|monte\s+carlo.*(?:dose|radiotherap|proton|brachy|linac)|beam\s+angle\s+optimiz|"
        r"artificial\s+pancreas|automated\s+insulin|closed[- ]loop\s+(?:insulin|glucose|glycemic|anesthesia|anaesthesia|propofol|vasopressor|drug\s+delivery|therapy|infusion)|"
        r"insulin\s+(?:dosing|control|mpc|bolus|pump|delivery)|glycemic\s+control|blood\s+glucose\s+(?:control|predict|forecast).*insulin|"
        r"propofol\s+(?:infusion|control|dosing|anesthesia)|anesthesia\s+(?:control|depth|closed[- ]loop)|vasopressor\s+(?:control|dosing|titrat)|"
        r"\bhifu\b|focused\s+ultrasound\s+(?:ablation|therapy|neuromod|thermal|transcranial)|"
        r"thermal\s+ablation|radiofrequency\s+ablation|\brf\s+ablation\b|microwave\s+ablation|cryoablation|electroporation|"
        r"point[- ]of[- ]care.*(?:diagnostic|microfluidic|assay|biosensor)|microfluidic\s+(?:diagnostic|chip|sorting|cell|assay)|"
        r"pharmacokinetic|pharmacodynamic|\bpk/pd\b|drug\s+delivery\s+(?:model|control|optimiz|simulat)|personalized\s+dosing)\b",
        re.I,
    )),
    ("T08_BSWS", re.compile(
        r"\b(\brppg\b|remote\s+photoplethysmogra|camera[- ]based\s+(?:heart\s+rate|vital|ppg|pulse)|"
        r"wearable\s+(?:ppg|ecg|eeg|emg|sensor|health|vital|monitor|device|patch|ring|band|imu|biosensor|ultrasound)|"
        r"cuffless\s+blood\s+pressure|blood\s+pressure\s+(?:estimation|monitoring).*(?:ppg|wearable|smartwatch|cuffless)|"
        r"smartwatch\s+(?:ecg|ppg|health|afib|sleep|vital|gait)|smart\s+ring|earable|hearable|"
        r"\bsemg\b|surface\s+emg|surface\s+electromyogra|myoelectric\s+(?:interface|gesture|decoding|hand|wearable)|"
        r"contactless\s+(?:vital|heart\s+rate|respirat|breathing|sleep|monitoring|sensing)|"
        r"(?:mmwave|radar|wifi|acoustic|rf)\s+(?:vital|heart\s+rate|respirat|breathing|sleep\s+apnea|ecg|cardiac|health)|"
        r"sleep\s+apnea.*(?:wearable|contactless|radar|acoustic|ppg|smartwatch)|"
        r"\bimu\b.*(?:gait|rehab|parkinson|tremor|fall|human\s+activity|joint\s+angle|wearable|biomechan)|"
        r"ballistocardiogra|\bbcg\b|seismocardiogra|\bscg\b|photoplethysmogra\w*\s+(?:wearable|motion|artifact|signal|bp|spo2)|"
        r"epidermal\s+(?:sensor|electronic|patch)|flexible\s+(?:biosensor|wearable\s+sensor)|ubiquitous\s+health)\b",
        re.I,
    )),
    ("T07_NRE", re.compile(
        r"\b(brain[- ]computer\s+interface|\bbci\b|neuropixels|spike\s+sorting|neural\s+decoding|intracortical|"
        r"\becog\b|\bseeg\b|deep\s+brain\s+stimulation|\bdbs\b|transcranial\s+magnetic|\btms\b|\btdcs\b|neuromodulat|"
        r"neuroprosthe|neurorehabilitat|motor\s+imagery|cochlear\s+implant|retinal\s+prosthe)\b",
        re.I,
    )),
    ("T01_BSP", re.compile(
        r"\b(electrocardiogra|\becg\b|\bekg\b|electroencephalogra|\beeg\b|photoplethysmogra|\bppg\b|"
        r"electromyogra|\bemg\b|polysomnogra|\bpsg\b|phonocardiogra|\bpcg\b|fetal\s+ecg|physiological\s+signal|biosignal)\b",
        re.I,
    )),
]

# Extra-broad proceedings title filter (used ONLY to decide which RSS/CoRL/PMLR/NeurIPS abstract pages to fetch)
PROC_ROBOTICS_TITLE_RE = re.compile(
    r"\b(surg|laparoscop|endoscop|catheter|needle|sutur|ultrasound|tissue|organ|biopsy|palpation|"
    r"exoskeleton|exosuit|prosthe|orthos|orthotic|rehabilit|assistive|gait|biomechan|musculoskeletal|"
    r"myoelectric|emg\b|wearable|medical|clinical|patient|biomedical|dental|retinal|microsurg|"
    r"continuum|concentric[- ]tube|tendon[- ]driven|wheelchair|walking\s+aid|stroke|parkinson|"
    r"ankle|knee|hand\s+rehab|limb|human[- ]in[- ]the[- ]loop|haptic.*(?:surg|rehab|assist|tissue)|"
    r"soft\s+robot.*(?:surg|medical|tissue|rehab|assist|wearable)|dvrk|da\s+vinci|anatomy|vascular)\b",
    re.I,
)

PROC_LAGGING_TITLE_RE = re.compile(
    r"\b(hemodynamic|haemodynamic|blood\s+flow|shear\s+stress|coronary|aort|cardiac|arrhythmi|myocardi|"
    r"ventricul|atrial|ecgi|pulmonary|airway|ventilat|respirat|cardiovascular|arterial|heart\s+valve|"
    r"surg|laparoscop|endoscop|catheter|needle|sutur|exoskeleton|exosuit|prosthe|orthos|orthotic|"
    r"musculoskeletal|opensim|gait|biomechan|soft[- ]tissue|tissue\s+deform|rehabilit|assistive\s+robot|"
    r"radiotherap|radiation\s+therapy|imrt\b|vmat\b|proton\s+therapy|brachytherap|fluence\s+map|dosimetr|"
    r"dose\s+(?:optim|predict|plan)|dvh\b|artificial\s+pancreas|insulin|glucose|glycemic|anesthesia|"
    r"anaesthesia|propofol|vasopressor|hifu\b|focused\s+ultrasound|ablation|microfluidic|pharmacokinet|"
    r"rppg\b|photoplethysmogra|ppg\b|cuffless|blood\s+pressure|smartwatch|wearable|earable|hearable|"
    r"semg\b|emg\b|myoelectric|contactless\s+vital|sleep\s+apnea|ballistocardiog|seismocardiog|"
    r"vital\s+sign|heart\s+rate|mmwave.*(?:vital|health|heart|breath|sleep)|radar.*(?:vital|health|heart|breath|sleep)|"
    r"brain[- ]computer|bci\b|neuropixels|spike\s+sort|neural\s+decod|ecog\b|seeg\b|dbs\b|tms\b|tdcs\b|"
    r"neuromodulat|neuroprosthe|motor\s+imagery|ecg\b|eeg\b|polysomnogra)\b",
    re.I,
)


def classify_lagging_theme(title: str, abstract: str = "", default: str = "") -> str:
    blob = f"{title} {abstract[:1600]}"
    for code, pat in LAGGING_THEME_PATTERNS:
        if pat.search(blob):
            return code
    return default


# ---------------------------------------------------------------------------
# HTTP / Repo / PDF Helpers
# ---------------------------------------------------------------------------
REPO_URL_RE = re.compile(
    r"(?:https?://(?:www\.)?)?(github\.com|gitlab\.com)/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)",
    re.I,
)

# Domains known to return HTTP 403 or JS anti-bot HTML instead of raw %PDF-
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
    "radiology.rsna.org",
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


def http_get(url: str, timeout: int = 20, max_bytes: int = 12 * 1024 * 1024, extra_headers: dict[str, str] | None = None) -> bytes | None:
    hdrs = {"User-Agent": UA}
    if extra_headers:
        hdrs.update(extra_headers)
    try:
        req = urllib.request.Request(url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read(max_bytes)
    except Exception:
        return None


def http_get_json(url: str, timeout: int = 20) -> dict | list | None:
    raw = http_get(url, timeout=timeout, max_bytes=12 * 1024 * 1024)
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8", errors="ignore"))
    except Exception:
        return None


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


def probe_pdf_url(url: str, timeout: int = 11) -> bool:
    """Fast 1 KB probe to verify URL serves a real %PDF- stream without 403/HTML challenge."""
    url = core.normalize_pdf_url(url)
    if not url or not url.startswith("http") or is_blocked_pdf_host(url):
        return False
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": UA, "Accept": "application/pdf,*/*", "Range": "bytes=0-1023"},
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
    if "iopscience.iop.org/" in low:
        return 1
    if "opg.optica.org/" in low or "osapublishing.org/" in low:
        return 2
    if "biorxiv.org/" in low or "medrxiv.org/" in low:
        return 3
    if "hal.science/" in low or "hal.archives-ouvertes.fr/" in low:
        return 4
    if "zenodo.org/" in low or "escholarship.org/" in low:
        return 5
    if any(k in low for k in ("pure.", "eprints.", "repository.", "dspace.", "ora.ox.ac.uk", "ethz.ch", "epfl.ch", "kit.edu", "dtu.dk", "ucl.ac.uk", "imperial.ac.uk", "cam.ac.uk", "harvard.edu", "mit.edu", "ugent.be", "kuleuven.be", "utwente.nl", "eur.nl", "unibe.ch", "uzh.ch")):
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


def resolve_epmc_pdf_and_hints(cand: dict[str, Any]) -> tuple[str, list[str]]:
    """Resolve best downloadable %PDF- URL + extract fullTextXML hint repos for a Europe PMC paper."""
    doi = (cand.get("doi") or "").strip()
    pmcid = (cand.get("pmcid") or "").strip()
    is_oa = cand.get("is_oa") == "Y"
    hints = list(cand.get("hint_repos") or [])

    # 1. Extract hint repos from Europe PMC OA fullTextXML (fast & rich!)
    if pmcid and is_oa:
        xml_bytes = http_get(
            f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
            timeout=15,
            max_bytes=4 * 1024 * 1024,
        )
        if xml_bytes:
            xml_txt = xml_bytes.decode("utf-8", errors="ignore")
            for hr in extract_hint_repos(xml_txt):
                if hr not in hints:
                    hints.append(hr)

    # 2. Collect candidate PDF URLs (deduplicated)
    pdf_cands: list[str] = []
    seen_u: set[str] = set()

    def add_u(u: str) -> None:
        if not u:
            return
        u = core.normalize_pdf_url(u.strip())
        if u and u.startswith("http") and not is_blocked_pdf_host(u) and u not in seen_u:
            seen_u.add(u)
            pdf_cands.append(u)

    # 2a. Direct IOPScience OA PDF for 10.1088/* (Physics in Medicine & Biology, Journal of Neural Engineering)
    if doi.startswith("10.1088/"):
        add_u(f"https://iopscience.iop.org/article/{doi}/pdf")

    # 2b. Europe PMC fullTextUrlList PDFs (non-blocked)
    for u in (cand.get("epmc_pdf_urls") or []):
        add_u(u)

    # 2c. Unpaywall API (best_oa_location + all oa_locations)
    if doi:
        uw = http_get_json(
            f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi, safe='')}?email={UNPAYWALL_EMAIL}",
            timeout=14,
        )
        if isinstance(uw, dict):
            locs = []
            if isinstance(uw.get("best_oa_location"), dict):
                locs.append(uw["best_oa_location"])
            for loc in (uw.get("oa_locations") or []):
                if isinstance(loc, dict):
                    locs.append(loc)
            for loc in locs:
                if loc.get("url_for_pdf"):
                    add_u(str(loc["url_for_pdf"]))
                if loc.get("url_for_landing_page"):
                    for derived in _landing_to_pdf_candidates(str(loc["url_for_landing_page"])):
                        add_u(derived)
                if loc.get("url"):
                    for derived in _landing_to_pdf_candidates(str(loc["url"])):
                        add_u(derived)

    # Sort & probe collected PDF candidates before querying bioRxiv/medRxiv
    pdf_cands.sort(key=_score_pdf_url)
    for u in pdf_cands[:8]:
        if probe_pdf_url(u, timeout=11):
            return u, hints

    # 2d. Fallback: api.biorxiv.org/pubs/{biorxiv,medrxiv}/{doi}
    if doi:
        for srv in ("biorxiv", "medrxiv"):
            bd = http_get_json(f"https://api.biorxiv.org/pubs/{srv}/{urllib.parse.quote(doi, safe='/')}", timeout=10)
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
# Channel B: Direct Open-Access 2025-2026 Conference Proceedings Scrapers
# ---------------------------------------------------------------------------
def scrape_channel_b_proceedings() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    log("=== [CHANNEL B] Scraping Direct OA 2025-2026 Proceedings (RSS, PMLR, NeurIPS 2025) ===")
    raw_items: list[dict[str, Any]] = []
    b_stats: dict[str, Any] = {}

    # 1. RSS 2025 (rss21) & RSS 2026 (rss22)
    for yr, tag in [(2025, "rss21"), (2026, "rss22")]:
        idx_url = f"https://www.roboticsproceedings.org/{tag}/index.html"
        raw = http_get(idx_url, timeout=25)
        if not raw:
            log(f"[CHANNEL B] Failed to fetch {idx_url}")
            continue
        txt = raw.decode("utf-8", errors="ignore")
        matches = re.findall(r'<a\s+href="(p\d+)\.html"[^>]*>([^<]+)</a>', txt, re.I)
        kept = 0
        seen_pid = set()
        for pid, raw_title in matches:
            if pid in seen_pid:
                continue
            seen_pid.add(pid)
            title = " ".join(html.unescape(raw_title).split())
            if not title or core.REJECT_TITLE_RE.search(title):
                continue
            if PROC_ROBOTICS_TITLE_RE.search(title) or PROC_LAGGING_TITLE_RE.search(title):
                theme = classify_lagging_theme(title, "", default="T09_BRB")
                raw_items.append({
                    "title": title,
                    "venue": "RSS",
                    "venue_tier": core.VENUE_TIERS["RSS"],
                    "pub_year": yr,
                    "pdf_url": f"https://www.roboticsproceedings.org/{tag}/{pid}.pdf",
                    "abs_url": f"https://www.roboticsproceedings.org/{tag}/{pid}.html",
                    "doi": "",
                    "hint_theme": theme,
                    "subchannel": f"rss_{yr}",
                })
                kept += 1
        b_stats[f"RSS_{yr}"] = {"total_listed": len(seen_pid), "matched_bme": kept}
        log(f"[CHANNEL B] RSS {yr} ({tag}): listed={len(seen_pid)} matched_bme={kept}")

    # 2. PMLR volumes: CoRL 2025 (v305), MIDL 2025 (v301), MIDL 2026 (v315), ICML 2025 (v267), ICML 2026 (v306)
    pmlr_vols = [
        ("CoRL", 2025, "v305", "robotics"),
        ("MIDL", 2025, "v301", "lagging"),
        ("MIDL", 2026, "v315", "lagging"),
        ("ICML", 2025, "v267", "lagging"),
        ("ICML", 2026, "v306", "lagging"),
    ]
    for venue, yr, vol, mode in pmlr_vols:
        vurl = f"https://proceedings.mlr.press/{vol}/"
        raw = http_get(vurl, timeout=30, max_bytes=20 * 1024 * 1024)
        if not raw:
            log(f"[CHANNEL B] Failed to fetch PMLR {vol} ({venue} {yr})")
            continue
        txt = raw.decode("utf-8", errors="ignore")
        blocks = re.findall(r'<div class="paper">(.*?)</div>', txt, re.S)
        kept = 0
        for blk in blocks:
            mt = re.search(r'<p class="title">(.*?)</p>', blk, re.S)
            if not mt:
                continue
            title = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", mt.group(1))).split())
            if not title or len(title) < 14 or core.REJECT_TITLE_RE.search(title):
                continue
            # Filter strictly for our lagging themes (don't pull T03_MIC segmentation!)
            if mode == "robotics":
                if not (PROC_ROBOTICS_TITLE_RE.search(title) or PROC_LAGGING_TITLE_RE.search(title)):
                    continue
                theme = classify_lagging_theme(title, "", default="T09_BRB")
            else:
                if not PROC_LAGGING_TITLE_RE.search(title):
                    continue
                theme = classify_lagging_theme(title, "", default="")
                # Skip T03_MIC-only papers in MIDL/ICML unless lagging theme matched
                if theme not in ("T06_CPS", "T09_BRB", "T10_TDST", "T08_BSWS", "T07_NRE", "T01_BSP"):
                    continue

            mpdf = re.search(r'href="(https?://[^"]+\.pdf)"', blk, re.I)
            if not mpdf:
                # Some PMLR volumes use relative pdf links
                mpdf2 = re.search(r'href="([^"]+\.pdf)"', blk, re.I)
                pdf_url = urllib.parse.urljoin(vurl, mpdf2.group(1)) if mpdf2 else ""
            else:
                pdf_url = mpdf.group(1)
            if not pdf_url:
                continue
            mabs = re.search(r'href="(https?://proceedings\.mlr\.press/[^"]+\.html)"', blk, re.I)
            abs_url = mabs.group(1) if mabs else ""
            raw_items.append({
                "title": title,
                "venue": venue,
                "venue_tier": core.VENUE_TIERS[venue],
                "pub_year": yr,
                "pdf_url": pdf_url,
                "abs_url": abs_url,
                "doi": "",
                "hint_theme": theme,
                "subchannel": f"pmlr_{venue.lower()}_{yr}",
            })
            kept += 1
        b_stats[f"PMLR_{venue}_{yr}_{vol}"] = {"total_listed": len(blocks), "matched_lagging": kept}
        log(f"[CHANNEL B] PMLR {vol} ({venue} {yr}): listed={len(blocks)} matched_lagging={kept}")

    # 3. NeurIPS 2025 Main Conference + Datasets & Benchmarks (vol38-main-conference)
    nurl = "https://proceedings.neurips.cc/paper_files/paper/2025/vol38-main-conference"
    raw = http_get(nurl, timeout=35, max_bytes=20 * 1024 * 1024)
    if raw:
        txt = raw.decode("utf-8", errors="ignore")
        ms = re.findall(r'<a[^>]+href="(/paper_files/paper/2025/hash/[^"]+)"[^>]*>([^<]+)</a>', txt)
        kept = 0
        seen_h = set()
        for href, raw_title in ms:
            if href in seen_h:
                continue
            seen_h.add(href)
            if "Creative_AI" in href:
                continue
            title = " ".join(html.unescape(raw_title).split())
            if not title or len(title) < 14 or core.REJECT_TITLE_RE.search(title):
                continue
            if not PROC_LAGGING_TITLE_RE.search(title):
                continue
            theme = classify_lagging_theme(title, "", default="")
            if theme not in ("T06_CPS", "T09_BRB", "T10_TDST", "T08_BSWS", "T07_NRE", "T01_BSP"):
                continue
            pdf_href = href.replace("/hash/", "/file/").replace("-Abstract-", "-Paper-").replace(".html", ".pdf")
            raw_items.append({
                "title": title,
                "venue": "NeurIPS",
                "venue_tier": core.VENUE_TIERS["NeurIPS"],
                "pub_year": 2025,
                "pdf_url": "https://proceedings.neurips.cc" + pdf_href,
                "abs_url": "https://proceedings.neurips.cc" + href,
                "doi": "",
                "hint_theme": theme,
                "subchannel": "neurips_2025",
            })
            kept += 1
        b_stats["NeurIPS_2025"] = {"total_listed": len(seen_h), "matched_lagging": kept}
        log(f"[CHANNEL B] NeurIPS 2025 (vol38-main-conference): listed={len(seen_h)} matched_lagging={kept}")

    # Enrich matched proceedings items with their abstract HTML + hint_repos (16 threads, fast!)
    def enrich_abs(item: dict[str, Any]) -> dict[str, Any]:
        abs_url = item.get("abs_url") or ""
        if not abs_url:
            item["abstract"] = ""
            item["hint_repos"] = []
            return item
        b = http_get(abs_url, timeout=12, max_bytes=512 * 1024)
        if b:
            page = html.unescape(b.decode("utf-8", errors="ignore"))
            # Extract abstract text cleanly
            plain = " ".join(re.sub(r"<script.*?</script>|<style.*?</style>|<[^>]+>", " ", page, flags=re.S | re.I).split())
            item["abstract"] = plain[:2400]
            item["hint_repos"] = extract_hint_repos(page)
            # Refine lagging theme using full abstract
            refined = classify_lagging_theme(item["title"], item["abstract"], default=item["hint_theme"])
            if refined:
                item["hint_theme"] = refined
        else:
            item["abstract"] = ""
            item["hint_repos"] = []
        return item

    log(f"[CHANNEL B] Enriching {len(raw_items)} proceedings items with abstracts & hint_repos...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        enriched = list(ex.map(enrich_abs, raw_items))

    # Deduplicate by norm_title
    deduped: list[dict[str, Any]] = []
    seen_t: set[str] = set()
    for it in enriched:
        nt = core.norm_title(it["title"])
        if nt in seen_t:
            continue
        seen_t.add(nt)
        deduped.append(it)

    log(f"[CHANNEL B DONE] {len(deduped)} unique proceedings candidates ready (with_hint_repo={sum(1 for x in deduped if x.get('hint_repos'))})")
    return deduped, b_stats


# ---------------------------------------------------------------------------
# Channel A: Europe PMC Targeted Lagging-Theme + Tier 1 CNS Discovery
# ---------------------------------------------------------------------------
KW_T06_CPS = (
    '(hemodynamics OR hemodynamic OR "blood flow" OR "wall shear stress" OR "fractional flow reserve" '
    'OR "coronary" OR "aortic aneurysm" OR "cardiac electrophysiology" OR "arrhythmia" OR "myocardial mechanics" '
    'OR "ventricular" OR "atrial fibrillation" OR "ECGI" OR "pulmonary mechanics" OR "airway CFD" '
    'OR "lung ventilation" OR "respiratory mechanics" OR "SimVascular" OR "openCARP" OR "CircAdapt" '
    'OR "cardiovascular digital twin" OR "heart valve" OR "aortic" OR "4D flow")'
)
KW_T09_BRB = (
    '("surgical robot" OR "da Vinci" OR "dVRK" OR "continuum robot" OR "concentric tube" '
    'OR "catheter navigation" OR "needle steering" OR "laparoscopic" OR "suturing" OR "exoskeleton" '
    'OR "exosuit" OR "prosthesis" OR "prosthetic" OR "orthosis" OR "orthotic" OR "musculoskeletal" '
    'OR "OpenSim" OR "inverse dynamics" OR "gait biomechanics" OR "soft tissue" OR "tissue deformation" '
    'OR "biomechanics" OR "biomechanical" OR "rehabilitation robot" OR "assistive robot" OR "finite element")'
)
KW_T10_TDST = (
    '("radiotherapy" OR "radiation therapy" OR "IMRT" OR "VMAT" OR "proton therapy" OR "brachytherapy" '
    'OR "fluence map" OR "dose optimization" OR "dose prediction" OR "treatment planning" OR "DVH" '
    'OR "dosimetry" OR "artificial pancreas" OR "automated insulin" OR "closed-loop glucose" '
    'OR "glycemic control" OR "closed-loop anesthesia" OR "propofol" OR "vasopressor" '
    'OR "HIFU" OR "focused ultrasound" OR "thermal ablation" OR "RF ablation" OR "radiofrequency ablation" '
    'OR "microfluidic diagnostic" OR "pharmacokinetic" OR "drug delivery")'
)
KW_T08_BSWS = (
    '("rPPG" OR "remote photoplethysmography" OR "wearable PPG" OR "cuffless blood pressure" '
    'OR "smartwatch" OR "wearable sensor" OR "wearable health" OR "wearable ECG" OR "earable" '
    'OR "sEMG" OR "surface electromyography" OR "myoelectric" OR "contactless vital" OR "sleep apnea" '
    'OR "IMU" OR "photoplethysmography" OR "wearable" OR "smart ring" OR "ballistocardiography" '
    'OR "seismocardiography" OR "mmWave" OR "ubiquitous health")'
)

GH_YEAR = '("github.com" OR "gitlab.com") AND (PUB_YEAR:2025 OR PUB_YEAR:2026)'

# Broad high-yield top journals in Europe PMC (queried per lagging theme)
BROAD_TOP_JOURNALS_1 = (
    '(JOURNAL:"Nature communications" OR JOURNAL:"Science advances" OR JOURNAL:"NPJ digital medicine" '
    'OR JOURNAL:"Proceedings of the National Academy of Sciences of the United States of America")'
)
BROAD_TOP_JOURNALS_2 = (
    '(JOURNAL:"IEEE journal of biomedical and health informatics" OR JOURNAL:"Medical image analysis" '
    'OR JOURNAL:"IEEE transactions on medical imaging" OR JOURNAL:"Magnetic resonance in medicine" '
    'OR JOURNAL:"Nature" OR JOURNAL:"Science" OR JOURNAL:"Cell" OR JOURNAL:"Nature medicine" '
    'OR JOURNAL:"Nature methods" OR JOURNAL:"Nature machine intelligence" OR JOURNAL:"Nature computational science" '
    'OR JOURNAL:"Nature biotechnology" OR JOURNAL:"Nature photonics" '
    'OR JOURNAL:"Journal of the American Medical Informatics Association : JAMIA")'
)

EPMC_QUERIES: list[tuple[str, str, int, str]] = [
    # --- A1: Pure Lagging-Theme & Tier-1 CNS Flagship Journals (ALL 2025-2026 github/gitlab papers!) ---
    ("EPMC_MedPhys", f'JOURNAL:"Medical physics" AND {GH_YEAR}', 250, "T10_TDST"),
    ("EPMC_PMB", f'JOURNAL:"Physics in medicine and biology" AND {GH_YEAR}', 250, "T10_TDST"),
    ("EPMC_ABME", f'JOURNAL:"Annals of biomedical engineering" AND {GH_YEAR}', 250, "T06_CPS"),
    ("EPMC_JBiomech", f'JOURNAL:"Journal of biomechanics" AND {GH_YEAR}', 250, "T09_BRB"),
    ("EPMC_BMMB", f'JOURNAL:"Biomechanics and modeling in mechanobiology" AND {GH_YEAR}', 250, "T09_BRB"),
    ("EPMC_TBME", f'(ISSN:"0018-9294" OR ISSN:"1558-2531") AND {GH_YEAR}', 250, "T01_BSP"),
    ("EPMC_TNSRE", f'(ISSN:"1534-4320" OR ISSN:"1558-0210") AND {GH_YEAR}', 250, "T07_NRE"),
    ("EPMC_JNE", f'(ISSN:"1741-2560" OR ISSN:"1741-2552") AND {GH_YEAR}', 250, "T07_NRE"),
    ("EPMC_CMAME_Robotics", f'(ISSN:"0045-7825" OR ISSN:"1879-2138" OR ISSN:"2576-3202" OR ISSN:"1552-3098" OR ISSN:"1941-0468" OR ISSN:"0278-3649" OR ISSN:"2470-9476") AND {GH_YEAR}', 250, "T09_BRB"),
    ("EPMC_NatBiomedEng", f'JOURNAL:"Nature biomedical engineering" AND {GH_YEAR}', 250, ""),
    ("EPMC_SciTranslMed", f'JOURNAL:"Science translational medicine" AND {GH_YEAR}', 250, ""),
    ("EPMC_Optics", f'(JOURNAL:"Biomedical optics express" OR JOURNAL:"Light, science & applications" OR ISSN:"2334-2536") AND {GH_YEAR}', 250, "T02_BIIP_TECH"),

    # --- A2: Mega Top Journals (NatComm, SciAdv, PNAS, npjDM, JBHI, MedIA, TMI, MRM, CNS) x 4 Lagging Themes ---
    ("EPMC_Top1_T06_CPS", f'{BROAD_TOP_JOURNALS_1} AND {GH_YEAR} AND {KW_T06_CPS}', 500, "T06_CPS"),
    ("EPMC_Top1_T09_BRB", f'{BROAD_TOP_JOURNALS_1} AND {GH_YEAR} AND {KW_T09_BRB}', 500, "T09_BRB"),
    ("EPMC_Top1_T10_TDST", f'{BROAD_TOP_JOURNALS_1} AND {GH_YEAR} AND {KW_T10_TDST}', 500, "T10_TDST"),
    ("EPMC_Top1_T08_BSWS", f'{BROAD_TOP_JOURNALS_1} AND {GH_YEAR} AND {KW_T08_BSWS}', 500, "T08_BSWS"),
    ("EPMC_Top2_T06_CPS", f'{BROAD_TOP_JOURNALS_2} AND {GH_YEAR} AND {KW_T06_CPS}', 400, "T06_CPS"),
    ("EPMC_Top2_T09_BRB", f'{BROAD_TOP_JOURNALS_2} AND {GH_YEAR} AND {KW_T09_BRB}', 400, "T09_BRB"),
    ("EPMC_Top2_T10_TDST", f'{BROAD_TOP_JOURNALS_2} AND {GH_YEAR} AND {KW_T10_TDST}', 400, "T10_TDST"),
    ("EPMC_Top2_T08_BSWS", f'{BROAD_TOP_JOURNALS_2} AND {GH_YEAR} AND {KW_T08_BSWS}', 400, "T08_BSWS"),

    # --- A3: Broad Europe PMC Lagging-Theme Backstop (catches any variant journal title/ISSN in EPMC_JOURNAL_MAP) ---
    ("EPMC_Any_T06_CPS", f'{GH_YEAR} AND {KW_T06_CPS}', 1000, "T06_CPS"),
    ("EPMC_Any_T09_BRB", f'{GH_YEAR} AND {KW_T09_BRB}', 1000, "T09_BRB"),
    ("EPMC_Any_T10_TDST", f'{GH_YEAR} AND {KW_T10_TDST}', 1000, "T10_TDST"),
    ("EPMC_Any_T08_BSWS", f'{GH_YEAR} AND {KW_T08_BSWS}', 1000, "T08_BSWS"),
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
        data = http_get_json(url, timeout=28)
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
        time.sleep(0.15)
    return total_hits, out


def discover_channel_a_epmc() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    log("=== [CHANNEL A] Discovering Europe PMC 2025-2026 Lagging-Theme & Tier-1 CNS Candidates ===")
    by_key: dict[str, dict[str, Any]] = {}
    seen_titles: set[str] = set()
    a_stats: dict[str, Any] = {"raw_scanned": 0, "matched_whitelist": 0, "queries": {}}

    for qname, qstr, max_items, default_theme in EPMC_QUERIES:
        total_hits, rows = query_epmc_paginated(qstr, max_items=max_items)
        a_stats["raw_scanned"] += len(rows)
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
            # Reject reviews/editorials/errata via pubTypeList + title
            ptypes = [str(p).lower() for p in ((r.get("pubTypeList") or {}).get("pubType") or [])]
            if any(p in ("review", "systematic review", "editorial", "letter", "comment", "erratum", "published erratum", "retraction", "news") for p in ptypes):
                continue
            title = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", str(r.get("title") or ""))).split()).rstrip(".")
            if not title or len(title) < 14 or core.REJECT_TITLE_RE.search(title):
                continue
            abstract = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", str(r.get("abstractText") or ""))).split())

            # Broad venue BME pre-filter
            if venue not in core.PURE_BME_VENUES:
                if not core.BME_BROAD_FILTER_RE.search(title + " " + abstract):
                    continue

            theme = classify_lagging_theme(title, abstract, default=default_theme)

            # For high-volume broad venues queried by lagging-theme packs, ensure we stay focused on lagging themes
            if qname.startswith(("EPMC_Top1_", "EPMC_Top2_", "EPMC_Any_")):
                if theme not in ("T06_CPS", "T09_BRB", "T10_TDST", "T08_BSWS", "T07_NRE", "T01_BSP"):
                    continue

            doi = (r.get("doi") or "").strip().lower()
            pmcid = (r.get("pmcid") or "").strip()
            nt = core.norm_title(title)
            key = doi or pmcid or nt
            if key in by_key or nt in seen_titles:
                continue
            seen_titles.add(nt)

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
                "subchannel": qname,
                "needs_pdf_resolve": True,
            }
            kept += 1

        a_stats["queries"][qname] = {"hitCount": total_hits, "scanned": len(rows), "matched_new": kept}
        log(f"[CHANNEL A] {qname:<22} hitCount={total_hits:>5} scanned={len(rows):>4} matched_new={kept:>4} | cum={len(by_key)}")

    cands = list(by_key.values())
    a_stats["matched_whitelist"] = len(cands)

    # Priority ordering: 4 lagging themes FIRST, Tier1/IOP/direct-OA first!
    lag_priority = {"T06_CPS": 0, "T09_BRB": 0, "T10_TDST": 0, "T08_BSWS": 0, "T07_NRE": 1, "T01_BSP": 1}
    tier_rank = {"Tier1-CNS": 0, "Tier2-BME": 1, "Tier1-CNS-Broad": 2, "Tier3-CCFA": 3}
    cands.sort(key=lambda c: (
        lag_priority.get(c["hint_theme"], 2),
        0 if (c["doi"].startswith("10.1088/") or c["epmc_pdf_urls"]) else 1,
        tier_rank.get(c["venue_tier"], 4),
        0 if c["is_oa"] == "Y" else 1,
        0 if c["pub_year"] == 2026 else 1,
        c["title"],
    ))
    log(
        f"[CHANNEL A DONE] raw_scanned={a_stats['raw_scanned']} unique_matched={len(cands)} "
        f"| by_theme={dict(Counter(c['hint_theme'] or 'UNSET' for c in cands).most_common())}"
    )
    return cands, a_stats


# ---------------------------------------------------------------------------
# 16-Thread Parallel Resolution & Verification
# ---------------------------------------------------------------------------
def compute_cumulative_wave2_and_pool() -> dict[str, Any]:
    rows = []
    mine = []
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
    return {
        "global_verified_pool_total": len(rows),
        "wave2_total_verified": len(mine),
        "wave2_by_year": dict(sorted(Counter(str(r.get("pub_year")) for r in mine).items())),
        "wave2_by_tier": dict(Counter(r.get("venue_tier", "") for r in mine).most_common()),
        "wave2_by_venue": dict(Counter(r.get("venue", "") for r in mine).most_common()),
        "wave2_by_hint_theme": dict(Counter(r.get("hint_theme") or "UNSET" for r in mine).most_common()),
    }


def write_summary(disc: dict[str, Any], ver: dict[str, Any], elapsed_s: float, status: str) -> None:
    summary = {
        "worker": "worker_wave2_epmc_proceedings",
        "source_channel": SOURCE_CHANNEL,
        "status": status,
        "updated_utc": core.utc_now(),
        "elapsed_seconds": round(elapsed_s, 1),
        "discovery": disc,
        "verification": ver,
        "cumulative_pool_snapshot": compute_cumulative_wave2_and_pool(),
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

    def run_one(cand: dict[str, Any]) -> None:
        maybe_refresh_dedup()
        nt = core.norm_title(cand["title"])
        doi = (cand.get("doi") or "").strip().lower()
        slug = core.make_slug(cand["venue"], int(cand["pub_year"]), cand["title"])

        with _DEDUP_LOCK:
            if nt in shared_titles or (doi and doi in shared_dois) or slug in in_flight or (core.PREFETCH_ROOT / slug).exists():
                with slock:
                    vstats["skipped_existing"] += 1
                return
            in_flight.add(slug)
            local_repos = set(shared_repos)
            local_titles = set(shared_titles)

        try:
            pdf_url = cand.get("pdf_url") or ""
            hints = list(cand.get("hint_repos") or [])

            if cand.get("needs_pdf_resolve"):
                pdf_url, hints = resolve_epmc_pdf_and_hints(cand)
                if not pdf_url:
                    with slock:
                        vstats["attempted"] += 1
                        vstats["no_downloadable_pdf"] += 1
                        done = vstats["attempted"] + vstats["skipped_existing"]
                        if done % 50 == 0 or done == total:
                            _emit_progress(done, total, vstats, disc_stats, t0)
                    return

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
                    log(
                        f"[VERIFIED #{vstats['verified_new']}] [{rec['pub_year']}] {rec['venue']} "
                        f"({rec['hint_theme']}) [{cand.get('subchannel')}] | {rec['repo_url']} | {rec['title'][:70]}"
                    )
                else:
                    vstats["failed_after_pdf"] += 1

                done = vstats["attempted"] + vstats["skipped_existing"]
                if done % 50 == 0 or done == total:
                    _emit_progress(done, total, vstats, disc_stats, t0)
        except Exception as e:
            with slock:
                vstats["attempted"] += 1
                vstats["failed_after_pdf"] += 1
            log(f"[ERR] {cand.get('title','')[:50]}: {type(e).__name__}: {e}")
        finally:
            with _DEDUP_LOCK:
                in_flight.discard(slug)

    def _snapshot(vs: dict[str, Any]) -> dict[str, Any]:
        return {
            "attempted": vs["attempted"],
            "skipped_existing": vs["skipped_existing"],
            "no_downloadable_pdf": vs["no_downloadable_pdf"],
            "verified_new": vs["verified_new"],
            "failed_after_pdf": vs["failed_after_pdf"],
            "by_subchannel": dict(vs["by_subchannel"].most_common()),
            "by_venue": dict(vs["by_venue"].most_common()),
            "by_year": dict(sorted(vs["by_year"].items())),
            "by_tier": dict(vs["by_tier"].most_common()),
            "by_hint_theme": dict(vs["by_hint_theme"].most_common()),
        }

    def _emit_progress(done: int, tot: int, vs: dict[str, Any], ds: dict[str, Any], start_t: float) -> None:
        log(
            f"[PROGRESS] {done}/{tot} | verified={vs['verified_new']} "
            f"| skipped={vs['skipped_existing']} | no_pdf={vs['no_downloadable_pdf']} "
            f"| failed_after_pdf={vs['failed_after_pdf']} | themes={dict(vs['by_hint_theme'])}"
        )
        if done % 100 == 0 or done == tot:
            write_summary(ds, _snapshot(vs), time.monotonic() - start_t, status="running")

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
    ap = argparse.ArgumentParser(description="Wave-2 Europe PMC + OA Proceedings BME Harvester")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only-proc", action="store_true", help="Run only Channel B proceedings")
    ap.add_argument("--only-epmc", action="store_true", help="Run only Channel A Europe PMC")
    args = ap.parse_args()

    t0 = time.monotonic()
    log("=== Starting Wave-2 BME Harvester (Europe PMC + Unpaywall/bioRxiv + Direct OA Proceedings) ===")

    proc_cands: list[dict[str, Any]] = []
    epmc_cands: list[dict[str, Any]] = []
    disc_stats: dict[str, Any] = {}

    if not args.only_epmc:
        proc_cands, b_stats = scrape_channel_b_proceedings()
        disc_stats["channel_b_proceedings"] = b_stats

    if not args.only_proc:
        epmc_cands, a_stats = discover_channel_a_epmc()
        disc_stats["channel_a_epmc"] = a_stats

    # Combine & deduplicate across Channel B (first — 100% direct PDFs!) and Channel A (Europe PMC)
    all_cands: list[dict[str, Any]] = []
    seen_nt: set[str] = set()
    for c in proc_cands + epmc_cands:
        nt = core.norm_title(c["title"])
        if nt in seen_nt:
            continue
        seen_nt.add(nt)
        all_cands.append(c)

    disc_stats["combined_unique_candidates"] = len(all_cands)
    disc_stats["combined_by_hint_theme"] = dict(Counter(c.get("hint_theme") or "UNSET" for c in all_cands).most_common())

    CANDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CANDS_PATH.open("w", encoding="utf-8") as fp:
        for c in all_cands:
            fp.write(json.dumps(c, ensure_ascii=False) + "\n")

    write_summary(disc_stats, {"verified_new": 0, "status": "verifying"}, time.monotonic() - t0, status="verifying")
    vstats = verify_all(all_cands, disc_stats, t0, max_workers=args.workers)
    elapsed = time.monotonic() - t0
    write_summary(disc_stats, vstats, elapsed, status="completed")
    log(
        f"=== WAVE-2 FINISHED in {elapsed:.1f}s | verified_new={vstats['verified_new']} "
        f"| by_hint_theme={vstats['by_hint_theme']} | by_year={vstats['by_year']} | by_tier={vstats['by_tier']} ==="
    )


if __name__ == "__main__":
    main()
