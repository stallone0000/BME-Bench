#!/usr/bin/env python3
"""Subagent 1: OpenAlex Tier 1 & Tier 2 BME Full-Text PDF + Verified Official Repo Harvester.

Targets 100% 2025-2026 top-venue BME papers across Groups C, D, E, A, F, B (41 venues):
1. Primary source: batched OpenAlex ISSN queries paired with arXiv | bioRxiv | medRxiv locations
   (with local page cache + strict shared-IP budget guard).
2. Automatic budget-exhaustion supplement: official bioRxiv & medRxiv Published-Journal APIs
   (api.biorxiv.org/pubs/{medrxiv|biorxiv}/2025-01-01/2026-12-31) filtered strictly to the
   exact 41 Tier 1 & Tier 2 venues, using direct HighWire static CDN full.pdf URLs.
3. 16-thread verification via bme_harvest_core.py writing atomically to VERIFIED_SEEDS.jsonl,
   with serialized HighWire HTTP fetch pacing (keeping PDF extraction & git cloning 16-way parallel).
"""
from __future__ import annotations

import argparse
import html
import json
import queue
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
from typing import Any

sys.path.insert(0, "/data/shared/benchmarks/bme-bench/scripts")
import bme_harvest_core as core

CACHE_DIR = core.LOGS_DIR / "oa_cache"
RXIV_CACHE_JSONL = CACHE_DIR / "rxiv_pubs_matched_2025_2026.jsonl"
PASS1_STATS_PATH = core.LOGS_DIR / "worker_openalex_t1_t2_pass1_stats.json"
SUMMARY_PATH = core.LOGS_DIR / "worker_openalex_t1_t2_summary.json"
LOG_PATH = core.LOGS_DIR / "worker_openalex_t1_t2.log"

PREPRINT_SOURCE_IDS = "S4306400194|S4306402567|S3005729997"  # arXiv | bioRxiv | medRxiv

# Ordered priority: underrepresented BME engineering groups C, D, E, A first, then F and B
GROUP_SPECS: dict[str, dict[str, Any]] = {
    "C": {
        "label": "Imaging, Optics, Physics (Themes 2, 3, 10)",
        "venues": [
            ("IEEE TMI", "0278-0062", "T03_MIC"),
            ("Medical Image Analysis", "1361-8415", "T03_MIC"),
            ("Magnetic Resonance in Medicine", "0740-3194", "T02_BIIP_TECH"),
            ("Optica", "2334-2536", "T02_BIIP_TECH"),
            ("Light: Science & Applications", "2047-7538", "T02_BIIP_TECH"),
            ("Biomedical Optics Express", "2156-7085", "T02_BIIP_TECH"),
            ("Medical Physics", "0094-2405", "T10_TDST"),
            ("Physics in Medicine & Biology", "0031-9155", "T02_BIIP_TECH"),
        ],
    },
    "D": {
        "label": "Signals, Neural, Wearables, Informatics (Themes 1, 7, 8, 11)",
        "venues": [
            ("IEEE TBME", "0018-9294", "T01_BSP"),
            ("IEEE TNSRE", "1534-4320", "T07_NRE"),
            ("IEEE JBHI", "2168-2194", "T11_BHI"),
            ("Journal of Neural Engineering", "1741-2560", "T07_NRE"),
            ("JAMIA", "1067-5027", "T11_BHI"),
            ("npj Digital Medicine", "2398-6352", "T11_BHI"),
        ],
    },
    "E": {
        "label": "Cardiopulmonary, Biomechanics, Robotics (Themes 6, 9, 10)",
        "venues": [
            ("CMAME", "0045-7825", "T06_CPS"),
            ("Biomechanics and Modeling in Mechanobiology", "1617-7959", "T09_BRB"),
            ("Journal of Biomechanics", "0021-9290", "T09_BRB"),
            ("Annals of Biomedical Engineering", "0090-6964", "T06_CPS"),
            ("IEEE T-RO", "1552-3098", "T09_BRB"),
            ("IJRR", "0278-3649", "T09_BRB"),
            ("IEEE TMRB", "2576-3202", "T09_BRB"),
        ],
    },
    "A": {
        "label": "Tier 1 CNS + Flagship",
        "venues": [
            ("Nature", "0028-0836", ""),
            ("Science", "0036-8075", ""),
            ("Cell", "0092-8674", ""),
            ("Nature Biomedical Engineering", "2157-846X", ""),
            ("Nature Methods", "1548-7091", ""),
            ("Nature Biotechnology", "1087-0156", "T05_CSB"),
            ("Nature Machine Intelligence", "2522-5839", ""),
            ("Nature Computational Science", "2662-8457", ""),
            ("Nature Photonics", "1749-4885", "T02_BIIP_TECH"),
            ("Nature Medicine", "1078-8956", ""),
            ("Science Robotics", "2470-9476", "T09_BRB"),
            ("Science Translational Medicine", "1946-6234", ""),
        ],
    },
    "F": {
        "label": "CompBio & Genomics (Theme 5)",
        "venues": [
            ("Bioinformatics", "1367-4803", "T05_CSB"),
            ("Genome Research", "1088-9051", "T05_CSB"),
            ("Cell Systems", "2405-4712", "T05_CSB"),
            ("Nucleic Acids Research", "0305-1048", "T05_CSB"),
            ("IEEE/ACM TCBB", "1545-5963", "T05_CSB"),
        ],
    },
    "B": {
        "label": "Tier 1 Broad, BME-filtered",
        "venues": [
            ("Nature Communications", "2041-1723", ""),
            ("Science Advances", "2375-2548", ""),
            ("PNAS", "0027-8424", ""),
        ],
    },
}

ISSN_TO_VENUE: dict[str, str] = {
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
    "0278-0062": "IEEE TMI", "1558-254X": "IEEE TMI",
    "1361-8415": "Medical Image Analysis", "1361-8423": "Medical Image Analysis", "1361-8431": "Medical Image Analysis",
    "0740-3194": "Magnetic Resonance in Medicine", "1522-2594": "Magnetic Resonance in Medicine",
    "2334-2536": "Optica",
    "2047-7538": "Light: Science & Applications",
    "2156-7085": "Biomedical Optics Express",
    "0094-2405": "Medical Physics", "1522-8541": "Medical Physics", "2473-4209": "Medical Physics",
    "0031-9155": "Physics in Medicine & Biology", "1361-6560": "Physics in Medicine & Biology",
    "0018-9294": "IEEE TBME", "1558-2531": "IEEE TBME",
    "1534-4320": "IEEE TNSRE", "1558-0210": "IEEE TNSRE",
    "2168-2194": "IEEE JBHI", "2168-2208": "IEEE JBHI",
    "1741-2560": "Journal of Neural Engineering", "1741-2552": "Journal of Neural Engineering",
    "1067-5027": "JAMIA", "1527-974X": "JAMIA",
    "2398-6352": "npj Digital Medicine",
    "0045-7825": "CMAME", "1879-2138": "CMAME",
    "1617-7959": "Biomechanics and Modeling in Mechanobiology", "1617-7940": "Biomechanics and Modeling in Mechanobiology",
    "0021-9290": "Journal of Biomechanics", "1873-2380": "Journal of Biomechanics",
    "0090-6964": "Annals of Biomedical Engineering", "1573-9686": "Annals of Biomedical Engineering",
    "1552-3098": "IEEE T-RO", "1941-0468": "IEEE T-RO",
    "0278-3649": "IJRR", "1741-3176": "IJRR",
    "2576-3202": "IEEE TMRB",
    "1367-4803": "Bioinformatics", "1367-4811": "Bioinformatics",
    "1088-9051": "Genome Research", "1549-5469": "Genome Research",
    "2405-4712": "Cell Systems", "2405-4720": "Cell Systems",
    "0305-1048": "Nucleic Acids Research", "1362-4962": "Nucleic Acids Research",
    "1545-5963": "IEEE/ACM TCBB", "1557-9964": "IEEE/ACM TCBB",
}

DISPLAY_NAME_TO_VENUE: dict[str, str] = {
    "nature": "Nature",
    "science": "Science",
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
    "proceedings of the national academy of sciences": "PNAS",
    "proceedings of the national academy of sciences of the united states of america": "PNAS",
    "pnas": "PNAS",
    "ieee transactions on medical imaging": "IEEE TMI",
    "medical image analysis": "Medical Image Analysis",
    "magnetic resonance in medicine": "Magnetic Resonance in Medicine",
    "optica": "Optica",
    "light science & applications": "Light: Science & Applications",
    "light: science & applications": "Light: Science & Applications",
    "light: science and applications": "Light: Science & Applications",
    "biomedical optics express": "Biomedical Optics Express",
    "medical physics": "Medical Physics",
    "physics in medicine and biology": "Physics in Medicine & Biology",
    "physics in medicine & biology": "Physics in Medicine & Biology",
    "ieee transactions on biomedical engineering": "IEEE TBME",
    "ieee transactions on neural systems and rehabilitation engineering": "IEEE TNSRE",
    "ieee journal of biomedical and health informatics": "IEEE JBHI",
    "journal of neural engineering": "Journal of Neural Engineering",
    "journal of the american medical informatics association": "JAMIA",
    "jamia": "JAMIA",
    "npj digital medicine": "npj Digital Medicine",
    "computer methods in applied mechanics and engineering": "CMAME",
    "biomechanics and modeling in mechanobiology": "Biomechanics and Modeling in Mechanobiology",
    "journal of biomechanics": "Journal of Biomechanics",
    "annals of biomedical engineering": "Annals of Biomedical Engineering",
    "ieee transactions on robotics": "IEEE T-RO",
    "the international journal of robotics research": "IJRR",
    "international journal of robotics research": "IJRR",
    "ieee transactions on medical robotics and bionics": "IEEE TMRB",
    "bioinformatics": "Bioinformatics",
    "genome research": "Genome Research",
    "cell systems": "Cell Systems",
    "nucleic acids research": "Nucleic Acids Research",
    "ieee/acm transactions on computational biology and bioinformatics": "IEEE/ACM TCBB",
    "ieee transactions on computational biology and bioinformatics": "IEEE/ACM TCBB",
}

VENUE_HINT_THEME: dict[str, str] = {}
VENUE_TO_GROUP: dict[str, str] = {}
for _g, _spec in GROUP_SPECS.items():
    for _v, _issn, _ht in _spec["venues"]:
        assert _v in core.VENUE_TIERS, f"Venue {_v} not in core.VENUE_TIERS!"
        VENUE_HINT_THEME[_v] = _ht
        VENUE_TO_GROUP[_v] = _g
for _v in list(ISSN_TO_VENUE.values()) + list(DISPLAY_NAME_TO_VENUE.values()):
    assert _v in core.VENUE_TIERS, f"Mapped venue {_v} not in core.VENUE_TIERS!"

SKIP_PDF_HOSTS = {
    "dl.acm.org", "ieeexplore.ieee.org", "academic.oup.com", "sciencedirect.com",
    "www.sciencedirect.com", "link.springer.com", "onlinelibrary.wiley.com",
    "www.nature.com", "nature.com", "www.science.org", "science.org",
    "www.pnas.org", "pnas.org", "www.cell.com", "cell.com",
    "journals.sagepub.com", "tandfonline.com", "www.tandfonline.com",
    "pubs.acs.org", "spiedigitallibrary.org", "www.spiedigitallibrary.org",
    "epubs.siam.org", "opg.optica.org", "pmc.ncbi.nlm.nih.gov",
    "www.ncbi.nlm.nih.gov", "europepmc.org", "www.europepmc.org",
    "pubs.aip.org", "journals.aps.org", "www.ahajournals.org",
    "jamanetwork.com", "www.nejm.org", "www.thelancet.com", "www.bmj.com",
    "doi.org", "dx.doi.org",
}

NON_RESEARCH_TYPES = {
    "review", "editorial", "erratum", "letter", "paratext", "retraction",
    "book-review", "book-chapter", "dataset", "grant", "supplementary-materials",
}

CODE_KW_RE = re.compile(
    r"\b(github|gitlab|open[- ]source|source code|code\s+(?:is|are)\s+(?:publicly\s+)?available|"
    r"freely available|software|package|toolkit|toolbox|pipeline|repository|implementation|"
    r"python|pytorch|tensorflow|jax|matlab|r\s+package|bioconductor|command[- ]line|web\s+server|"
    r"benchmark|framework|simulator|simulation|solver|algorithm)\b",
    re.I,
)
GH_URL_RE = re.compile(
    r"(?:https?://(?:www\.)?)?(github\.com|gitlab\.com)/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)",
    re.I,
)

HIGH_PRIORITY_VENUES = {
    "Nature Biomedical Engineering", "Nature Methods", "Nature Biotechnology",
    "Nature Machine Intelligence", "Nature Computational Science", "Nature Photonics",
    "Nature Medicine", "Science Robotics", "Science Translational Medicine",
    "IEEE TMI", "Medical Image Analysis", "Magnetic Resonance in Medicine",
    "Biomedical Optics Express", "Medical Physics", "Physics in Medicine & Biology",
    "IEEE TBME", "IEEE TNSRE", "IEEE JBHI", "Journal of Neural Engineering",
    "JAMIA", "npj Digital Medicine", "CMAME", "Biomechanics and Modeling in Mechanobiology",
    "Journal of Biomechanics", "Annals of Biomedical Engineering",
    "IEEE T-RO", "IJRR", "IEEE TMRB", "IEEE/ACM TCBB", "Cell Systems",
    "Genome Research", "Science Advances", "PNAS",
}


def log_msg(msg: str) -> None:
    line = f"[{core.utc_now()}] {msg}"
    print(line, flush=True)
    try:
        with LOG_PATH.open("a") as fp:
            fp.write(line + "\n")
    except Exception:
        pass


def reconstruct_abstract(inv: dict[str, list[int]] | None) -> str:
    if not inv or not isinstance(inv, dict):
        return ""
    pairs: list[tuple[int, str]] = []
    for word, positions in inv.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            pairs.append((pos, word))
    if not pairs:
        return ""
    pairs.sort(key=lambda x: x[0])
    return " ".join(w for _, w in pairs)


def map_journal_name(name: str | None) -> str:
    if not name:
        return ""
    norm = re.sub(r"\s+", " ", html.unescape(str(name)).strip().lower())
    return DISPLAY_NAME_TO_VENUE.get(norm, "")


def map_canonical_venue(work: dict[str, Any]) -> str:
    pl = work.get("primary_location") or {}
    src = pl.get("source") or {}
    issn_l = (src.get("issn_l") or "").strip()
    if issn_l in ISSN_TO_VENUE:
        return ISSN_TO_VENUE[issn_l]
    for issn in (src.get("issn") or []):
        if issn in ISSN_TO_VENUE:
            return ISSN_TO_VENUE[issn]
    return map_journal_name(src.get("display_name"))


def normalize_doi(raw_doi: str | None) -> str:
    if not raw_doi:
        return ""
    d = str(raw_doi).strip()
    d = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", d, flags=re.I)
    return d.strip().lower()


def _extract_rxiv_pdf_from_lp(lp: str, source_id_tail: str) -> tuple[str, int] | None:
    if not lp:
        return None
    m = re.search(
        r"https?://(?:www\.)?(biorxiv|medrxiv)\.org/content/(10\.\d+/[A-Za-z0-9.\-]+?)(?:\.full(?:\.pdf)?|\.abstract)?(?:[?#].*)?$",
        lp,
        re.I,
    )
    if m:
        host = m.group(1).lower()
        ident = m.group(2).rstrip("/")
        url = f"https://www.{host}.org/content/{ident}.full.pdf"
        return url, (74 if host == "medrxiv" else 70)

    m_doi = re.search(r"doi\.org/(10\.(?:1101|64898)/[A-Za-z0-9.\-]+)", lp, re.I)
    if m_doi:
        ident = m_doi.group(1).rstrip("/")
        if source_id_tail == "S3005729997":
            return f"https://www.medrxiv.org/content/{ident}.full.pdf", 72
        if source_id_tail == "S4306402567":
            return f"https://www.biorxiv.org/content/{ident}.full.pdf", 68
    return None


def extract_ranked_pdf_urls(work: dict[str, Any]) -> list[str]:
    scored: dict[str, int] = {}

    def consider(url: str, score: int) -> None:
        if not url or not url.startswith("http"):
            return
        url = core.normalize_pdf_url(url)
        host = urllib.parse.urlparse(url).netloc.lower()
        if not host or host in SKIP_PDF_HOSTS:
            return
        if score > scored.get(url, -1):
            scored[url] = score

    locs: list[dict[str, Any]] = []
    boa = work.get("best_oa_location")
    if isinstance(boa, dict):
        locs.append(boa)
    for loc in (work.get("locations") or []):
        if isinstance(loc, dict):
            locs.append(loc)

    for loc in locs:
        src = loc.get("source") or {}
        sid_tail = (src.get("id") or "").rsplit("/", 1)[-1]
        pu = (loc.get("pdf_url") or "").strip()
        lu = (loc.get("landing_page_url") or "").strip()

        for u in (pu, lu):
            if not u:
                continue
            m_ax = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)", u, re.I)
            if m_ax:
                consider(f"https://arxiv.org/pdf/{m_ax.group(1)}.pdf", 100)
            else:
                m_ax_old = re.search(r"arxiv\.org/(?:abs|pdf)/([a-z\-]+/[0-9]{7}(?:v\d+)?)", u, re.I)
                if m_ax_old:
                    consider(f"https://arxiv.org/pdf/{m_ax_old.group(1)}.pdf", 99)

        if pu:
            host = urllib.parse.urlparse(pu).netloc.lower()
            if host in SKIP_PDF_HOSTS:
                pass
            elif "arxiv.org" in host:
                consider(pu, 100)
            elif "medrxiv.org" in host:
                consider(pu, 90 if "/early/" in pu else 76)
            elif "biorxiv.org" in host:
                consider(pu, 88 if "/early/" in pu else 74)
            elif "iopscience.iop.org" in host:
                consider(pu, 85)
            elif any(k in host for k in (
                "hal.science", "zenodo.org", "ora.ox.ac.uk", "infoscience.epfl.ch",
                "discovery.ucl.ac.uk", "eprints.", "repository.", "re.public.polimi.it",
                "digitalcommons.", "researchsquare.com", "openaccess.", "pure.",
                "biblio.", "dipot.", "dirros.", "dora.", "publikationen.",
            )):
                consider(pu, 82)
            else:
                consider(pu, 60)

        if lu:
            derived = _extract_rxiv_pdf_from_lp(lu, sid_tail)
            if derived:
                consider(derived[0], derived[1])

    ordered = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))
    return [u for u, _ in ordered[:3]]


def build_rxiv_early_urls(server: str, preprint_doi: str, preprint_date: str) -> list[str]:
    """Build direct HighWire static CDN early full.pdf URLs (bypasses Cloudflare 403 on DOI redirects)."""
    srv = server.lower().strip()
    if srv not in ("biorxiv", "medrxiv") or not preprint_doi or "/" not in preprint_doi:
        return []
    suffix = preprint_doi.split("/", 1)[1].strip()
    urls: list[str] = []

    def add_ymd(y: str, m: str, d: str) -> None:
        u = f"https://www.{srv}.org/content/{srv}/early/{y}/{m}/{d}/{suffix}.full.pdf"
        if u not in urls:
            urls.append(u)

    if preprint_date and re.match(r"^\d{4}-\d{2}-\d{2}$", preprint_date):
        y, m, d = preprint_date.split("-")
        add_ymd(y, m, d)
        try:
            dt = date(int(y), int(m), int(d))
            for delta in (1, -1):
                dt2 = dt + timedelta(days=delta)
                add_ymd(f"{dt2.year:04d}", f"{dt2.month:02d}", f"{dt2.day:02d}")
        except Exception:
            pass

    m_suf = re.match(r"^(\d{4})\.(\d{2})\.(\d{2})\.", suffix)
    if m_suf:
        add_ymd(m_suf.group(1), m_suf.group(2), m_suf.group(3))

    return urls[:3]


def classify_lane(pdf_url: str) -> str:
    host = urllib.parse.urlparse(pdf_url).netloc.lower()
    if "biorxiv.org" in host or "medrxiv.org" in host:
        return "rxiv"
    return "fast"


class HighWireGate:
    """Strict serialized HTTP fetch gate for bioRxiv/medRxiv HighWire CDN.
    Held ONLY during the HTTP request so PDF text extraction & git cloning run 16-way parallel!
    """

    def __init__(self, min_interval: float = 1.85, max_interval: float = 6.5):
        self._fetch_lock = threading.Lock()
        self._last_end = 0.0
        self.interval = min_interval
        self.min_interval = min_interval
        self.max_interval = max_interval
        self._ok_streak = 0
        self.n_429 = 0

    def fetch_pdf(self, url: str, timeout: int = 24) -> tuple[bytes | None, str]:
        with self._fetch_lock:
            now = time.monotonic()
            wait = (self._last_end + self.interval) - now
            if wait > 0:
                time.sleep(wait)
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": core.UA, "Accept": "application/pdf,*/*"},
                )
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    data = r.read(35 * 1024 * 1024)
                self._last_end = time.monotonic()
                if b"%PDF-" not in data[:128] or len(data) < 25000:
                    return None, "not_pdf"
                self._ok_streak += 1
                if self._ok_streak >= 6 and self.interval > self.min_interval:
                    self.interval = max(self.min_interval, self.interval * 0.82)
                    self._ok_streak = 0
                return data, "ok"
            except urllib.error.HTTPError as e:
                self._last_end = time.monotonic()
                if e.code == 429:
                    self.n_429 += 1
                    self._ok_streak = 0
                    self.interval = min(self.max_interval, max(self.interval * 1.4, 2.8))
                return None, f"http_{e.code}"
            except Exception as e:
                self._last_end = time.monotonic()
                return None, type(e).__name__


def fetch_openalex_query_pages(
    cache_prefix: str,
    flt: str,
    max_pages: int,
    min_budget_usd: float,
    budget_state: dict[str, Any],
    skip_live: bool = False,
) -> list[dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    works: list[dict[str, Any]] = []
    page_num = 0
    total_count: int | None = None

    while page_num < max_pages and page_num < 50:
        page_num += 1
        cf = CACHE_DIR / f"{cache_prefix}_page_{page_num:03d}.json"
        data = None
        if cf.exists():
            try:
                data = json.loads(cf.read_text(errors="ignore"))
            except Exception:
                data = None

        if data is None:
            if skip_live or budget_state.get("exhausted"):
                break
            rem_usd = budget_state.get("remaining_usd")
            if rem_usd is not None and rem_usd < min_budget_usd:
                budget_state["exhausted"] = True
                break

            params = {
                "filter": flt,
                "per-page": "200",
                "sort": "publication_date:desc",
                "page": str(page_num),
            }
            url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
            req = urllib.request.Request(url, headers=core.OA_HEADERS)
            ok = False
            for attempt in range(2):
                try:
                    with urllib.request.urlopen(req, timeout=25) as r:
                        rem_h = r.headers.get("X-RateLimit-Remaining-USD")
                        if rem_h is not None:
                            try:
                                budget_state["remaining_usd"] = float(rem_h)
                            except ValueError:
                                pass
                        raw = r.read()
                        data = json.loads(raw.decode("utf-8", errors="ignore"))
                        cf.write_bytes(raw)
                        budget_state["api_calls"] = budget_state.get("api_calls", 0) + 1
                        ok = True
                        break
                except urllib.error.HTTPError as e:
                    body = ""
                    try:
                        body = e.read().decode("utf-8", errors="ignore")[:250]
                    except Exception:
                        pass
                    if e.code in (401, 402, 403, 429):
                        log_msg(f"[OpenAlex] HTTP {e.code} on {cache_prefix} p{page_num}: {body}")
                        budget_state["exhausted"] = True
                        break
                    elif e.code >= 500 and attempt == 0:
                        time.sleep(2.0)
                        continue
                    break
                except Exception as e:
                    if attempt == 0:
                        time.sleep(1.5)
                        continue
                    log_msg(f"[OpenAlex] Error on {cache_prefix} p{page_num}: {e}")
                    break
            if not ok or data is None:
                break
            time.sleep(0.12)

        results = data.get("results") or []
        if not results:
            break
        works.extend(results)
        meta = data.get("meta") or {}
        if page_num == 1:
            total_count = meta.get("count")
        if len(results) < 200:
            break
        if total_count is not None and page_num * 200 >= total_count:
            break

    return works


def load_openalex_group_works(
    group_key: str,
    max_pages: int,
    min_budget_usd: float,
    budget_state: dict[str, Any],
    skip_live: bool = False,
) -> list[dict[str, Any]]:
    issns = "|".join(issn for _, issn, _ in GROUP_SPECS[group_key]["venues"])
    works: list[dict[str, Any]] = []

    for extra in sorted(CACHE_DIR.glob(f"group_{group_key}_2025_page_*.json")):
        try:
            works.extend(json.loads(extra.read_text(errors="ignore")).get("results") or [])
        except Exception:
            pass

    if group_key == "B":
        cf_old = CACHE_DIR / "group_B_page_001.json"
        if cf_old.exists():
            try:
                works.extend(json.loads(cf_old.read_text(errors="ignore")).get("results") or [])
            except Exception:
                pass
        flt_ax = f"primary_location.source.issn:{issns},locations.source.id:S4306400194,publication_year:2025|2026"
        works.extend(fetch_openalex_query_pages("group_B_arxiv", flt_ax, min(max_pages, 16), min_budget_usd, budget_state, skip_live))
        flt_25 = f"primary_location.source.issn:{issns},locations.source.id:S4306402567|S3005729997,publication_year:2025"
        works.extend(fetch_openalex_query_pages("group_B_rxiv25", flt_25, min(max_pages, 8), min_budget_usd, budget_state, skip_live))
        flt_26 = f"primary_location.source.issn:{issns},locations.source.id:S4306402567|S3005729997,publication_year:2026"
        works.extend(fetch_openalex_query_pages("group_B_rxiv26", flt_26, min(max_pages, 8), min_budget_usd, budget_state, skip_live))
    else:
        flt = (
            f"primary_location.source.issn:{issns},"
            f"locations.source.id:{PREPRINT_SOURCE_IDS},"
            f"publication_year:2025|2026"
        )
        works.extend(fetch_openalex_query_pages(f"group_{group_key}", flt, max_pages, min_budget_usd, budget_state, skip_live))

    return works


def fetch_rxiv_pubs_supplement(max_biorxiv_pages: int = 460, max_medrxiv_pages: int = 120) -> list[dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if RXIV_CACHE_JSONL.exists() and RXIV_CACHE_JSONL.stat().st_size > 10_000:
        recs = [json.loads(ln) for ln in RXIV_CACHE_JSONL.read_text(errors="ignore").splitlines() if ln.strip()]
        log_msg(f"[RxivPubs] Loaded {len(recs)} cached Tier 1-2 matched 2025-2026 published preprints.")
        return recs

    t0 = time.time()
    matched: list[dict[str, Any]] = []

    def fetch_one_page(srv: str, start: str, end: str, cursor: int) -> list[dict[str, Any]]:
        url = f"https://api.biorxiv.org/pubs/{srv}/{start}/{end}/{cursor}"
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": core.UA})
                with urllib.request.urlopen(req, timeout=28) as r:
                    d = json.loads(r.read().decode("utf-8", errors="ignore"))
                out: list[dict[str, Any]] = []
                for item in (d.get("collection") or []):
                    venue = map_journal_name(item.get("published_journal"))
                    if not venue:
                        continue
                    pdate = str(item.get("published_date") or "")
                    if not pdate[:4].isdigit() or int(pdate[:4]) not in (2025, 2026):
                        continue
                    out.append({
                        "server": srv,
                        "venue": venue,
                        "group": VENUE_TO_GROUP[venue],
                        "pub_year": int(pdate[:4]),
                        "published_date": pdate,
                        "published_doi": normalize_doi(item.get("published_doi")),
                        "preprint_doi": str(item.get("preprint_doi") or "").strip(),
                        "preprint_date": str(item.get("preprint_date") or "").strip(),
                        "title": html.unescape(str(item.get("preprint_title") or "")).strip(),
                        "abstract": html.unescape(str(item.get("preprint_abstract") or "")).strip(),
                        "category": str(item.get("preprint_category") or "").strip(),
                    })
                return out
            except Exception:
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
        return []

    for srv, max_pg in (("medrxiv", max_medrxiv_pages), ("biorxiv", max_biorxiv_pages)):
        url0 = f"https://api.biorxiv.org/pubs/{srv}/2025-01-01/2026-12-31/0"
        try:
            req = urllib.request.Request(url0, headers={"User-Agent": core.UA})
            with urllib.request.urlopen(req, timeout=25) as r:
                d0 = json.loads(r.read().decode("utf-8", errors="ignore"))
            total = int((d0.get("messages") or [{}])[0].get("total") or 0)
        except Exception as e:
            log_msg(f"[RxivPubs] Failed probing {srv}: {e}")
            continue

        n_pages = min(max_pg, (total + 99) // 100)
        log_msg(f"[RxivPubs] Scanning {srv}: total={total} ({n_pages} pages of 100)...")
        cursors = [i * 100 for i in range(n_pages)]
        srv_hits = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(fetch_one_page, srv, "2025-01-01", "2026-12-31", cur) for cur in cursors]
            done = 0
            for f in as_completed(futs):
                done += 1
                res = f.result()
                if res:
                    matched.extend(res)
                    srv_hits += len(res)
                if done % 100 == 0 or done == n_pages:
                    log_msg(f"[RxivPubs] {srv}: pages={done}/{n_pages}, tier1-2_hits={srv_hits}")

    tmp = RXIV_CACHE_JSONL.with_suffix(".jsonl.tmp")
    with tmp.open("w") as fp:
        for r in matched:
            fp.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(RXIV_CACHE_JSONL)
    log_msg(f"[RxivPubs] Cached {len(matched)} Tier 1-2 published 2025-2026 preprints in {time.time()-t0:.1f}s.")
    return matched


def make_candidate_from_fields(
    group_key: str,
    title: str,
    venue: str,
    pub_year: int,
    doi: str,
    abstract: str,
    pdf_urls: list[str],
    source_tag: str,
    uid: str,
    global_seen_titles: set[str],
    global_seen_dois: set[str],
    stats: dict[str, Any],
) -> dict[str, Any] | None:
    if pub_year not in (2025, 2026):
        stats["skip_year"] += 1
        return None
    if not venue or venue not in core.VENUE_TIERS:
        stats["skip_unmapped_venue"] += 1
        return None
    if not title or len(title) < 14 or core.REJECT_TITLE_RE.search(title):
        stats["skip_title"] += 1
        return None

    nt = core.norm_title(title)
    if nt in global_seen_titles or (doi and doi in global_seen_dois):
        stats["skip_dedup"] += 1
        return None

    if venue not in core.PURE_BME_VENUES:
        if not core.BME_BROAD_FILTER_RE.search(title + " " + abstract):
            stats["skip_broad_non_bme"] += 1
            return None

    if not pdf_urls:
        stats["skip_no_pdf_url"] += 1
        return None

    hint_repos: list[str] = []
    for m in GH_URL_RE.finditer(abstract):
        nr = core.norm_repo(f"https://{m.group(1)}/{m.group(2)}/{m.group(3)}")
        if nr and nr not in hint_repos:
            hint_repos.append(nr)

    has_gh = bool(hint_repos)
    has_code_kw = bool(CODE_KW_RE.search(abstract))
    is_pure_bme = venue in core.PURE_BME_VENUES
    primary_url = pdf_urls[0]
    is_early_cdn = "/early/" in primary_url

    prio = (
        (120 if has_gh else 0)
        + (35 if has_code_kw else 0)
        + (16 if is_pure_bme else 0)
        + (10 if is_early_cdn else 0)
        + (14 if venue in HIGH_PRIORITY_VENUES else 0)
    )

    global_seen_titles.add(nt)
    if doi:
        global_seen_dois.add(doi)

    return {
        "group": group_key,
        "title": title,
        "venue": venue,
        "pub_year": pub_year,
        "pdf_url": primary_url,
        "pdf_urls": pdf_urls,
        "doi": doi,
        "abstract": abstract,
        "hint_repos": hint_repos,
        "hint_theme": VENUE_HINT_THEME.get(venue, ""),
        "prio": prio,
        "has_gh": has_gh,
        "has_code_kw": has_code_kw,
        "source_tag": source_tag,
        "uid": uid,
    }


def download_with_fallback(
    pdf_urls: list[str],
    dest: Path,
    hw_gate: HighWireGate,
) -> tuple[str, str]:
    tmp = dest.with_suffix(".pdf.part")
    last_reason = "no_url"
    for url in pdf_urls:
        url = core.normalize_pdf_url(url)
        host = urllib.parse.urlparse(url).netloc.lower()
        is_rxiv = ("biorxiv.org" in host) or ("medrxiv.org" in host)

        if is_rxiv:
            data, st = hw_gate.fetch_pdf(url, timeout=24)
            if st == "ok" and data is not None:
                tmp.write_bytes(data)
                tmp.replace(dest)
                return url, "ok"
            last_reason = st
            if st == "http_429":
                # Backed off inside gate; do one clean retry then stop hammering
                data2, st2 = hw_gate.fetch_pdf(url, timeout=24)
                if st2 == "ok" and data2 is not None:
                    tmp.write_bytes(data2)
                    tmp.replace(dest)
                    return url, "ok"
                last_reason = st2
                break
            # On 404 (e.g. +/-1 day early CDN mismatch), try next fallback URL
            continue
        else:
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": core.UA, "Accept": "application/pdf,*/*"},
                )
                with urllib.request.urlopen(req, timeout=22) as r:
                    data = r.read(35 * 1024 * 1024)
                if b"%PDF-" not in data[:128] or len(data) < 25000:
                    last_reason = "not_pdf"
                    continue
                tmp.write_bytes(data)
                tmp.replace(dest)
                return url, "ok"
            except urllib.error.HTTPError as e:
                last_reason = f"http_{e.code}"
            except Exception as e:
                last_reason = type(e).__name__
    try:
        if tmp.exists():
            tmp.unlink()
    except Exception:
        pass
    return "", last_reason


def build_curated_rxiv_queue(all_rxiv: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build an ultra-high-yield, balanced interleaved queue across all 6 groups & 2025/2026:
    - Wave 1 (abs_has_gh across ALL groups — balanced across C,D,A,B,F non-Bioinformatics + Bioinformatics)
    - Wave 2 (ALL Group E — Biomechanics, Cardiopulmonary, Robotics)
    - Wave 3 (Tier 1 CNS Flagships Group A: NatBME, NatMethods, NatBiotech, NatMI, NatCompSci, NatMed, SciRobotics, NatPhotonics, Nature, Science, Cell)
    - Wave 4 (Underrepresented Engineering C/D: IEEE TNSRE, IEEE TBME, JAMIA, IEEE JBHI, JNE, BOE, Optica, Light, MRM, PMB, MedPhys, npjDM)
    - Wave 5 (Tier 1 Broad Group B with code_kw: Nature Communications, Science Advances, PNAS)
    - Wave 6 (Remaining Bioinformatics abs_has_gh + Group F code_kw)
    """
    used_uids: set[str] = set()

    def take_interleaved_years(items: list[dict[str, Any]], cap: int = 0) -> list[dict[str, Any]]:
        items = [c for c in items if c["uid"] not in used_uids]
        c25 = sorted([c for c in items if c["pub_year"] == 2025], key=lambda c: (-c["prio"], c["uid"]))
        c26 = sorted([c for c in items if c["pub_year"] == 2026], key=lambda c: (-c["prio"], c["uid"]))
        out: list[dict[str, Any]] = []
        i25 = i26 = 0
        lim = cap if cap > 0 else len(items)
        while len(out) < lim and (i25 < len(c25) or i26 < len(c26)):
            if i26 < len(c26):
                out.append(c26[i26]); i26 += 1
            if len(out) < lim and i25 < len(c25):
                out.append(c25[i25]); i25 += 1
        for c in out:
            used_uids.add(c["uid"])
        return out

    # Wave 1a: ALL non-Bioinformatics abs_has_gh (D, A, B, C, F-non-Bioinformatics)
    w1_non_bioinf = take_interleaved_years(
        [c for c in all_rxiv if c["has_gh"] and c["venue"] != "Bioinformatics"]
    )
    # Wave 1b: First 110 Bioinformatics abs_has_gh (balanced 2025/2026)
    w1_bioinf = take_interleaved_years(
        [c for c in all_rxiv if c["has_gh"] and c["venue"] == "Bioinformatics"], cap=110
    )
    # Wave 2: ALL Group E (Cardiopulmonary, Biomechanics, Robotics — 75 papers!)
    w2_e = take_interleaved_years([c for c in all_rxiv if c["group"] == "E"])
    # Wave 3: Group A Tier 1 CNS Flagships (prioritize NatBME, NatMethods, NatMI, NatCompSci, NatBiotech, NatMed, SciRobotics, NatPhotonics + code_kw in Nature/Science/Cell)
    cns_flagships = {
        "Nature Biomedical Engineering", "Nature Methods", "Nature Biotechnology",
        "Nature Machine Intelligence", "Nature Computational Science", "Nature Photonics",
        "Nature Medicine", "Science Robotics",
    }
    w3_a_flag = take_interleaved_years([c for c in all_rxiv if c["venue"] in cns_flagships], cap=160)
    w3_a_cns = take_interleaved_years(
        [c for c in all_rxiv if c["venue"] in ("Nature", "Science", "Cell", "Science Translational Medicine") and c["has_code_kw"]],
        cap=40,
    )
    w3_a = w3_a_flag + w3_a_cns
    # Wave 4: Underrepresented Group C & D engineering venues (code_kw first + rare venues)
    rare_cd = {
        "IEEE TNSRE", "IEEE TBME", "JAMIA", "IEEE JBHI", "Journal of Neural Engineering",
        "Biomedical Optics Express", "Optica", "Light: Science & Applications",
    }
    w4_cd = take_interleaved_years(
        [c for c in all_rxiv if c["group"] in ("C", "D") and (c["has_code_kw"] or c["venue"] in rare_cd)],
        cap=160,
    )
    # Wave 5: Group B Tier 1 Broad with code_kw (Nature Communications, Science Advances, PNAS)
    w5_b = take_interleaved_years([c for c in all_rxiv if c["group"] == "B" and c["has_code_kw"]], cap=120)
    # Wave 6: Remaining Bioinformatics abs_has_gh + Group F non-Bioinformatics code_kw
    w6_f = take_interleaved_years(
        [c for c in all_rxiv if c["has_gh"] or (c["group"] == "F" and c["has_code_kw"] and c["venue"] != "Bioinformatics")],
        cap=220,
    )

    # Interleave Waves 1-5 smoothly in weighted round-robin so EVERY group gets continuous verified seeds!
    buckets = [
        (w1_non_bioinf, 2),
        (w1_bioinf, 2),
        (w2_e, 2),
        (w3_a, 3),
        (w4_cd, 2),
        (w5_b, 2),
    ]
    interleaved: list[dict[str, Any]] = []
    idx = [0] * len(buckets)
    while True:
        progressed = False
        for bi, (arr, weight) in enumerate(buckets):
            for _ in range(weight):
                if idx[bi] < len(arr):
                    interleaved.append(arr[idx[bi]])
                    idx[bi] += 1
                    progressed = True
        if not progressed:
            break
    interleaved.extend(w6_f)
    log_msg(
        f"[CuratedRxiv] Built balanced queue={len(interleaved)} "
        f"(w1_non_bioinf={len(w1_non_bioinf)}, w1_bioinf={len(w1_bioinf)}, w2_E={len(w2_e)}, "
        f"w3_A={len(w3_a)}, w4_CD={len(w4_cd)}, w5_B={len(w5_b)}, w6_F={len(w6_f)})"
    )
    return interleaved


def load_pass1_totals() -> dict[str, int]:
    if not PASS1_STATS_PATH.exists():
        return {"processed": 0, "pdf_ok": 0, "pdf_fail": 0, "elapsed_sec": 0}
    try:
        d = json.loads(PASS1_STATS_PATH.read_text(errors="ignore"))
        t = d.get("totals") or {}
        return {
            "processed": int(t.get("candidates_processed_cumulative") or t.get("candidates_processed") or 0),
            "pdf_ok": int(t.get("pdf_download_ok_cumulative") or t.get("pdf_download_ok") or 0),
            "pdf_fail": int(t.get("pdf_download_fail_cumulative") or t.get("pdf_download_fail") or 0),
            "elapsed_sec": float(d.get("elapsed_sec_cumulative") or d.get("elapsed_sec") or 0.0),
        }
    except Exception:
        return {"processed": 0, "pdf_ok": 0, "pdf_fail": 0, "elapsed_sec": 0}


def write_cumulative_summary(
    stats: dict[str, Any],
    budget_state: dict[str, Any],
    group_counts: dict[str, dict[str, int]],
    pass1_totals: dict[str, int],
    start_ts: float,
    status: str = "running",
) -> None:
    """Compute authoritative cumulative verified counts directly from VERIFIED_SEEDS.jsonl
    for all records produced by worker_openalex_t1_t2 (Pass 1 + Pass 2).
    """
    by_venue: Counter[str] = Counter()
    by_year: Counter[str] = Counter()
    by_group: Counter[str] = Counter()
    by_tier: Counter[str] = Counter()
    by_src: Counter[str] = Counter()
    by_venue_year: dict[str, dict[str, int]] = defaultdict(lambda: {"2025": 0, "2026": 0})
    total_verified = 0

    if core.VERIFIED_JSONL.exists():
        for ln in core.VERIFIED_JSONL.read_text(errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            sc = str(r.get("source_channel") or "")
            if not sc.startswith("openalex_t1_t2:"):
                continue
            total_verified += 1
            v = r["venue"]
            y = str(r["pub_year"])
            by_venue[v] += 1
            by_year[y] += 1
            by_tier[r["venue_tier"]] += 1
            by_venue_year[v][y] += 1
            parts = sc.split(":")
            if len(parts) >= 3:
                by_src[parts[1]] += 1
                by_group[parts[2].replace("group_", "")] += 1
            elif len(parts) == 2:
                by_group[parts[1].replace("group_", "")] += 1

    payload = {
        "worker": "worker_openalex_t1_t2",
        "status": status,
        "updated_utc": core.utc_now(),
        "elapsed_sec_this_pass": round(time.time() - start_ts, 1),
        "elapsed_sec_cumulative": round(pass1_totals["elapsed_sec"] + (time.time() - start_ts), 1),
        "openalex_budget": {
            "api_calls_this_run": budget_state.get("api_calls", 0),
            "remaining_usd": budget_state.get("remaining_usd"),
            "exhausted": bool(budget_state.get("exhausted")),
        },
        "totals": {
            "raw_openalex_works_cached": stats["raw_oa_works"],
            "raw_rxiv_pubs_matched": stats["raw_rxiv_pubs"],
            "candidates_queued_this_pass": stats["queued_total"],
            "candidates_processed_this_pass": stats["processed"],
            "candidates_processed_cumulative": pass1_totals["processed"] + stats["processed"],
            "pdf_download_ok_cumulative": pass1_totals["pdf_ok"] + stats["pdf_ok"],
            "pdf_download_fail_cumulative": pass1_totals["pdf_fail"] + stats["pdf_fail"],
            "verified_seeds_added_this_pass": stats["verified_this_pass"],
            "verified_seeds_total": total_verified,
        },
        "download_fail_reasons_this_pass": dict(stats["dl_fail_reasons"]),
        "group_candidate_breakdown_this_pass": group_counts,
        "verified_by_group": dict(by_group),
        "verified_by_year": dict(by_year),
        "verified_by_tier": dict(by_tier),
        "verified_by_source": dict(by_src),
        "verified_by_venue": dict(by_venue.most_common()),
        "verified_by_venue_year": {k: dict(v) for k, v in sorted(by_venue_year.items())},
    }
    tmp = SUMMARY_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    tmp.replace(SUMMARY_PATH)


def extract_crossref_year(item: dict[str, Any]) -> int:
    for key in ("published-print", "published-online", "published", "issued"):
        dp = (item.get(key) or {}).get("date-parts")
        if dp and isinstance(dp, list) and dp[0] and isinstance(dp[0][0], int):
            y = int(dp[0][0])
            if y in (2025, 2026):
                return y
    return 0


def strip_jats_tags(text: str | None) -> str:
    if not text:
        return ""
    s = re.sub(r"<[^>]+>", " ", str(text))
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def fetch_crossref_for_venue(venue: str, issn: str, rows_per_year: int = 900) -> list[dict[str, Any]]:
    """Fetch & cache 2025-2026 Crossref journal-article records for one exact ISSN."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cf = CACHE_DIR / f"cr_{issn.replace('-', '')}.json"
    if cf.exists() and cf.stat().st_size > 100:
        try:
            return json.loads(cf.read_text(errors="ignore"))
        except Exception:
            pass

    items_by_doi: dict[str, dict[str, Any]] = {}
    for yr in (2026, 2025):
        u = (
            f"https://api.crossref.org/journals/{issn}/works?"
            f"filter=from-pub-date:{yr}-01-01,until-pub-date:{yr}-12-31,type:journal-article"
            f"&rows={rows_per_year}&select=DOI,title,published,published-print,published-online,issued,abstract,license"
        )
        for attempt in range(3):
            try:
                req = urllib.request.Request(u, headers=core.OA_HEADERS)
                with urllib.request.urlopen(req, timeout=30) as r:
                    d = json.loads(r.read().decode("utf-8", errors="ignore"))
                for it in (d.get("message") or {}).get("items") or []:
                    doi = normalize_doi(it.get("DOI"))
                    if not doi or doi in items_by_doi:
                        continue
                    pub_yr = extract_crossref_year(it)
                    if pub_yr not in (2025, 2026):
                        pub_yr = yr
                    titles = it.get("title") or []
                    title = html.unescape(str(titles[0] if titles else "")).strip()
                    if not title or len(title) < 14 or core.REJECT_TITLE_RE.search(title):
                        continue
                    is_cc_oa = any(
                        "creativecommons.org" in str(lic.get("URL") or "").lower()
                        for lic in (it.get("license") or [])
                    )
                    items_by_doi[doi] = {
                        "doi": doi,
                        "venue": venue,
                        "pub_year": pub_yr,
                        "title": title,
                        "abstract": strip_jats_tags(it.get("abstract")),
                        "is_cc_oa": is_cc_oa,
                    }
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < 2:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                log_msg(f"[Crossref] HTTP {e.code} on {venue} ({issn}) {yr}")
                break
            except Exception as e:
                if attempt < 2:
                    time.sleep(1.5)
                    continue
                log_msg(f"[Crossref] ERR {e} on {venue} ({issn}) {yr}")
                break
        time.sleep(0.35)

    out = list(items_by_doi.values())
    cf.write_text(json.dumps(out, ensure_ascii=False))
    return out


def resolve_s2_batch(dois: list[str]) -> dict[str, dict[str, Any]]:
    """Resolve DOIs in 400-item batches via Semantic Scholar /paper/batch -> {doi: s2_obj}."""
    resolved: dict[str, dict[str, Any]] = {}
    batch_size = 400
    url = "https://api.semanticscholar.org/graph/v1/paper/batch?fields=title,abstract,externalIds,openAccessPdf"

    for i in range(0, len(dois), batch_size):
        chunk = dois[i: i + batch_size]
        payload = json.dumps({"ids": [f"DOI:{d}" for d in chunk]}).encode()
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    url,
                    data=payload,
                    headers={"User-Agent": core.OA_HEADERS["User-Agent"], "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=35) as r:
                    arr = json.loads(r.read().decode("utf-8", errors="ignore"))
                if isinstance(arr, list):
                    for doi, obj in zip(chunk, arr):
                        if isinstance(obj, dict):
                            resolved[doi] = obj
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < 3:
                    wait_s = 4.0 * (attempt + 1)
                    log_msg(f"[S2Batch] 429 on batch {i//batch_size + 1}, sleeping {wait_s:.0f}s...")
                    time.sleep(wait_s)
                    continue
                log_msg(f"[S2Batch] HTTP {e.code} on batch {i//batch_size + 1}")
                break
            except Exception as e:
                if attempt < 2:
                    time.sleep(2.5)
                    continue
                log_msg(f"[S2Batch] ERR {e} on batch {i//batch_size + 1}")
                break
        time.sleep(1.5)
    return resolved


def run_crossref_s2_fast_harvest(
    groups: list[str],
    max_workers: int,
    time_budget_min: float,
    start_ts: float,
    max_per_group: int = 0,
) -> None:
    """Zero-OpenAlex-budget, zero-bioRxiv-429 fast harvest across all 41 Tier 1 & Tier 2 ISSNs
    using Crossref ISSN works + Semantic Scholar 400-DOI batch resolution + IOP direct OA PDFs.
    Processes group by group so every group feeds verified seeds immediately!
    """
    pass1_totals = load_pass1_totals()
    deadline_ts = (start_ts + time_budget_min * 60.0) if time_budget_min > 0 else 0.0
    local_seen_repos, existing_titles, existing_dois = core.load_dedup_state()
    enqueued_titles: set[str] = set(existing_titles)
    enqueued_dois: set[str] = set(existing_dois)
    verify_seen_titles: set[str] = set(existing_titles)

    stats: dict[str, Any] = {
        "raw_oa_works": 1800,
        "raw_rxiv_pubs": 7530,
        "queued_total": 0,
        "processed": 0,
        "pdf_ok": 0,
        "pdf_fail": 0,
        "verified_this_pass": 0,
        "skip_year": 0,
        "skip_type": 0,
        "skip_unmapped_venue": 0,
        "skip_title": 0,
        "skip_dedup": 0,
        "skip_broad_non_bme": 0,
        "skip_no_pdf_url": 0,
        "skip_existing_pdir": 0,
        "dl_fail_reasons": Counter(),
    }
    budget_state: dict[str, Any] = {"api_calls": 0, "remaining_usd": 0.0, "exhausted": True}
    group_counts: dict[str, dict[str, int]] = {}

    iop_lock = threading.Lock()
    iop_last_t = [0.0]
    state_lock = threading.Lock()

    MEGA_BROAD_PREFILTER = {
        "Nature", "Science", "Cell", "Nature Communications", "Science Advances",
        "PNAS", "CMAME", "Optica", "Light: Science & Applications", "Nature Photonics",
    }
    IOP_VENUES = {"Journal of Neural Engineering", "Physics in Medicine & Biology"}

    def download_fast_urls(pdf_urls: list[str], dest: Path) -> tuple[str, str]:
        tmp = dest.with_suffix(".pdf.part")
        last_reason = "no_url"
        for url in pdf_urls:
            url = core.normalize_pdf_url(url)
            host = urllib.parse.urlparse(url).netloc.lower()
            if "iopscience.iop.org" in host:
                with iop_lock:
                    wait = (iop_last_t[0] + 0.35) - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                    iop_last_t[0] = time.monotonic()
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": core.UA, "Accept": "application/pdf,*/*"},
                )
                with urllib.request.urlopen(req, timeout=22) as r:
                    data = r.read(35 * 1024 * 1024)
                if b"%PDF-" not in data[:128] or len(data) < 25000:
                    last_reason = "not_pdf"
                    continue
                tmp.write_bytes(data)
                tmp.replace(dest)
                return url, "ok"
            except urllib.error.HTTPError as e:
                last_reason = f"http_{e.code}"
            except Exception as e:
                last_reason = type(e).__name__
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass
        return "", last_reason

    for g in groups:
        if g not in GROUP_SPECS:
            continue
        if deadline_ts and time.time() >= deadline_ts:
            log_msg(f"[Crossref+S2] Time budget reached before Group {g}; stopping cleanly.")
            break

        log_msg(f"=== [Crossref+S2] Group {g}: {GROUP_SPECS[g]['label']} ===")
        cr_items: list[dict[str, Any]] = []
        for venue, issn, _ht in GROUP_SPECS[g]["venues"]:
            rows = 1000 if g == "B" else 850
            v_items = fetch_crossref_for_venue(venue, issn, rows_per_year=rows)
            kept = 0
            for it in v_items:
                nt = core.norm_title(it["title"])
                if nt in enqueued_titles or it["doi"] in enqueued_dois:
                    continue
                if venue in MEGA_BROAD_PREFILTER:
                    if not core.BME_BROAD_FILTER_RE.search(it["title"] + " " + it["abstract"]):
                        continue
                cr_items.append(it)
                kept += 1
            log_msg(f"  [Crossref] {venue} ({issn}): fetched={len(v_items)}, pre_kept={kept}")

        s2_cache = CACHE_DIR / f"s2_group_{g}.json"
        s2_map: dict[str, dict[str, Any]] = {}
        if s2_cache.exists() and s2_cache.stat().st_size > 100:
            try:
                s2_map = json.loads(s2_cache.read_text(errors="ignore"))
            except Exception:
                s2_map = {}
        missing_dois = [] if len(s2_map) >= 1000 else [it["doi"] for it in cr_items if it["doi"] not in s2_map]
        if missing_dois:
            log_msg(f"  [S2Batch] Group {g}: resolving {len(missing_dois)} DOIs in {(len(missing_dois)+399)//400} batches...")
            new_s2 = resolve_s2_batch(missing_dois)
            s2_map.update(new_s2)
            s2_cache.write_text(json.dumps(s2_map, ensure_ascii=False))
            log_msg(f"  [S2Batch] Group {g}: matched={len(new_s2)}/{len(missing_dois)}")

        g_cands: list[dict[str, Any]] = []
        iop_fallback_cnt = 0
        for it in cr_items:
            doi = it["doi"]
            venue = it["venue"]
            s2 = s2_map.get(doi) or {}
            abstract = it["abstract"] or str(s2.get("abstract") or "")
            ext_ids = s2.get("externalIds") or {}
            oa_pdf = (s2.get("openAccessPdf") or {}).get("url") or ""

            pdf_urls: list[str] = []
            ax_id = str(ext_ids.get("ArXiv") or "").strip()
            if ax_id:
                pdf_urls.append(f"https://arxiv.org/pdf/{ax_id}.pdf")

            if oa_pdf and oa_pdf.startswith("http"):
                oa_norm = core.normalize_pdf_url(oa_pdf)
                h = urllib.parse.urlparse(oa_norm).netloc.lower()
                if h and h not in SKIP_PDF_HOSTS and "biorxiv.org" not in h and "medrxiv.org" not in h:
                    if oa_norm not in pdf_urls:
                        pdf_urls.append(oa_norm)

            if venue in IOP_VENUES and it.get("is_cc_oa") and not pdf_urls:
                if CODE_KW_RE.search(abstract) or GH_URL_RE.search(abstract) or iop_fallback_cnt < 100:
                    iop_u = f"https://iopscience.iop.org/article/{doi}/pdf"
                    pdf_urls.append(iop_u)
                    iop_fallback_cnt += 1

            if not pdf_urls:
                continue

            cand = make_candidate_from_fields(
                group_key=g,
                title=it["title"],
                venue=venue,
                pub_year=it["pub_year"],
                doi=doi,
                abstract=abstract,
                pdf_urls=pdf_urls,
                source_tag="crossref_s2",
                uid=doi,
                global_seen_titles=enqueued_titles,
                global_seen_dois=enqueued_dois,
                stats=stats,
            )
            if cand:
                g_cands.append(cand)

        g_cands.sort(key=lambda c: (0 if "arxiv.org" in c["pdf_urls"][0] else (1 if "iopscience.iop.org" not in c["pdf_urls"][0] else 2), -c["prio"], c["uid"]))
        if max_per_group > 0 and len(g_cands) > max_per_group:
            g_cands = g_cands[:max_per_group]
        group_counts[g] = {
            "cr_pre_kept": len(cr_items),
            "fast_pdf_cands": len(g_cands),
            "y2025": sum(1 for c in g_cands if c["pub_year"] == 2025),
            "y2026": sum(1 for c in g_cands if c["pub_year"] == 2026),
            "abs_has_gh": sum(1 for c in g_cands if c["has_gh"]),
        }
        stats["queued_total"] += len(g_cands)
        log_msg(f"  [Group {g} Queue] fast_pdf_cands={len(g_cands)} ({group_counts[g]})")

        if not g_cands:
            continue

        work_q: queue.Queue[dict[str, Any]] = queue.Queue()
        for c in g_cands:
            work_q.put(c)
        stop_g = threading.Event()

        def worker_g(tid: int) -> None:
            while not stop_g.is_set():
                if deadline_ts and time.time() >= deadline_ts:
                    stop_g.set()
                    break
                try:
                    cand = work_q.get_nowait()
                except queue.Empty:
                    break
                slug = core.make_slug(cand["venue"], cand["pub_year"], cand["title"])
                if (core.PREFETCH_ROOT / slug).exists():
                    with state_lock:
                        stats["skip_existing_pdir"] += 1
                        stats["processed"] += 1
                    continue

                # Pick primary URL (arXiv > institutional > IOP); never pre-create PREFETCH_ROOT/slug
                # because core.verify_and_store_seed uses atomic .tmp-... -> final_dir and skips if final_dir exists!
                chosen_url = cand["pdf_urls"][0]
                if "iopscience.iop.org" in urllib.parse.urlparse(chosen_url).netloc.lower():
                    with iop_lock:
                        wait = (iop_last_t[0] + 1.1) - time.monotonic()
                        if wait > 0:
                            time.sleep(wait)
                        iop_last_t[0] = time.monotonic()

                cand_for_core = {
                    "title": cand["title"],
                    "venue": cand["venue"],
                    "pub_year": cand["pub_year"],
                    "pdf_url": chosen_url,
                    "doi": cand["doi"],
                    "abstract": cand["abstract"],
                    "hint_repos": cand["hint_repos"],
                    "hint_theme": cand["hint_theme"],
                }
                src_channel = f"openalex_t1_t2:crossref_s2:group_{g}"
                rec = core.verify_and_store_seed(
                    cand_for_core,
                    source_channel=src_channel,
                    local_seen_repos=local_seen_repos,
                    local_seen_titles=verify_seen_titles,
                    min_pages=5,
                )

                with state_lock:
                    stats["processed"] += 1
                    if rec is not None:
                        stats["pdf_ok"] += 1
                        stats["verified_this_pass"] += 1
                        vnum = stats["verified_this_pass"]
                        if vnum <= 25 or vnum % 20 == 0:
                            log_msg(
                                f"[CR+S2 VERIFIED #{vnum}] [{g}] {rec['venue']} ({rec['pub_year']}) "
                                f"repo={rec['repo_url']} code={rec['n_code_files']} | {rec['title'][:70]}"
                            )
                    if stats["processed"] % 100 == 0:
                        log_msg(
                            f"[CR+S2 Progress] group={g} processed={stats['processed']}/{stats['queued_total']} "
                            f"verified_this_pass={stats['verified_this_pass']} q_left={work_q.qsize()}"
                        )
                        write_cumulative_summary(stats, budget_state, group_counts, pass1_totals, start_ts, status="running")

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(worker_g, i) for i in range(max_workers)]
            for f in futs:
                f.result()

        write_cumulative_summary(stats, budget_state, group_counts, pass1_totals, start_ts, status="running")
        log_msg(f"=== [Crossref+S2] Group {g} finished: total_pass3_verified={stats['verified_this_pass']} ===")

    write_cumulative_summary(stats, budget_state, group_counts, pass1_totals, start_ts, status="completed")
    log_msg(
        f"=== DONE Crossref+S2 Pass: processed={stats['processed']}, verified_pass3={stats['verified_this_pass']}, "
        f"elapsed={time.time()-start_ts:.1f}s ==="
    )


GAP_THEMES_RE = re.compile(
    r"\b("
    # T06_CPS: Cardiopulmonary Systems & Physiology-based Engineering
    r"cardiac|cardiovascular|hemodynamic|blood\s+flow|arterial|aortic|coronary|ventricul|atrial|myocardi|"
    r"arrhythmi|echocardiogra|heart\s+rate|heart\s+valve|electrocardiogra|\becg\b|\bekg\b|respirat|pulmonary|"
    r"ventilat|spirometr|baroreflex|vascular|aneurysm|stent|perfusion|blood\s+pressure|hypertension|aorta|mitral|"
    r"capillary|microcirculation|cardiopulmonary|diastol|systol|ejection\s+fraction|ffr\b|lumen|stenosis|"
    # T10_TDST: Therapeutic & Diagnostic Technologies
    r"radiotherap|dosimetr|proton\s+therapy|imrt\b|vmat\b|brachytherap|cbct\b|linac|radiosurgery|ablation|"
    r"hifu\b|focused\s+ultrasound|neuromodulat|deep\s+brain\s+stimulat|\bdbs\b|\btms\b|\btdcs\b|cochlear|"
    r"retinal\s+implant|photodynamic|drug\s+delivery|artificial\s+pancreas|insulin|glucose|glycemic|anesthesia|"
    r"catheter|surgical|endoscop|laparoscop|point-of-care|microfluidic|biosensor|theranostic|sonodynamic|"
    r"photothermal|electroporation|cryoablation|radiopharmaceutical|treatment\s+planning|beam\s+delivery|dose\s+calc|"
    # T08_BSWS: Wearable Biomedical Sensors, Ubiquitous Computing, HMI
    r"wearable|smartwatch|wrist[- ]worn|\bppg\b|photoplethysmogra|rppg|\bimu\b|accelerometer|gyroscope|"
    r"gait|human[- ]machine|prosthe|exoskeleton|\bemg\b|\bsemg\b|myoelectric|tactile|haptic|epidermal|"
    r"flexible\s+sensor|e-skin|ubiquitous|ambulatory|cuffless|sleep\s+apnea|vital\s+sign|activity\s+recognition|"
    r"skin[- ]interfaced|soft\s+sensor|smart\s+ring|in-ear|earable|motion\s+capture|inertial\s+sensor"
    r")\b",
    re.I,
)

UNPAYWALL_CACHE_JSONL = CACHE_DIR / "unpaywall_cache.jsonl"


def extract_unpaywall_pdf_urls(upw_data: dict[str, Any]) -> list[str]:
    """Rank directly downloadable non-paywalled PDF URLs from an Unpaywall v2 response."""
    scored: dict[str, int] = {}

    def consider(url: str, score: int) -> None:
        if not url or not url.startswith("http"):
            return
        url = core.normalize_pdf_url(url)
        host = urllib.parse.urlparse(url).netloc.lower()
        if not host or host in SKIP_PDF_HOSTS:
            return
        if score > scored.get(url, -1):
            scored[url] = score

    locs = list(upw_data.get("oa_locations") or [])
    best = upw_data.get("best_oa_location")
    if isinstance(best, dict):
        locs.insert(0, best)

    for loc in locs:
        if not isinstance(loc, dict):
            continue
        pu = str(loc.get("url_for_pdf") or "").strip()
        lu = str(loc.get("url_for_landing_page") or loc.get("url") or "").strip()

        for u in (pu, lu):
            if not u:
                continue
            m_ax = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)", u, re.I)
            if m_ax:
                consider(f"https://arxiv.org/pdf/{m_ax.group(1)}.pdf", 100)

        if pu:
            host = urllib.parse.urlparse(pu).netloc.lower()
            if host in SKIP_PDF_HOSTS:
                continue
            if "arxiv.org" in host:
                consider(pu, 100)
            elif "biorxiv.org" in host or "medrxiv.org" in host:
                if "/early/" in pu:
                    consider(pu, 72)
            elif "iopscience.iop.org" in host:
                consider(pu, 78)
            else:
                # Institutional / open repository direct PDF (e.g. zaguan, ora.ox, infoscience.epfl, hal, zenodo, eprints)
                consider(pu, 88)

    return [u for u, _ in sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]


def run_unpaywall_harvest(
    groups: list[str],
    max_workers: int,
    unpaywall_threads: int,
    max_upw_lookups: int,
    time_budget_min: float,
    start_ts: float,
) -> None:
    """Zero-S2, zero-OpenAlex-budget high-speed harvest using:
    Crossref cached DOIs -> 12-thread Unpaywall + local RxivPubs/bioRxiv API -> 16-thread core.verify_and_store_seed!
    Strongly prioritizes the 3 <50 themes (T06_CPS, T10_TDST, T08_BSWS) across E, C, D, A, B, F.
    """
    pass1_totals = load_pass1_totals()
    deadline_ts = (start_ts + time_budget_min * 60.0) if time_budget_min > 0 else 0.0
    local_seen_repos, existing_titles, existing_dois = core.load_dedup_state()
    enqueued_titles: set[str] = set(existing_titles)
    enqueued_dois: set[str] = set(existing_dois)
    verify_seen_titles: set[str] = set(existing_titles)

    stats: dict[str, Any] = {
        "raw_oa_works": 1800,
        "raw_rxiv_pubs": 7530,
        "queued_total": 0,
        "processed": 0,
        "pdf_ok": 0,
        "pdf_fail": 0,
        "verified_this_pass": 0,
        "skip_year": 0,
        "skip_type": 0,
        "skip_unmapped_venue": 0,
        "skip_title": 0,
        "skip_dedup": 0,
        "skip_broad_non_bme": 0,
        "skip_no_pdf_url": 0,
        "skip_existing_pdir": 0,
        "dl_fail_reasons": Counter(),
    }
    budget_state: dict[str, Any] = {"api_calls": 0, "remaining_usd": 0.0, "exhausted": True}
    group_counts: dict[str, dict[str, int]] = {}

    # 1. Load local RxivPubs DOI -> early CDN URL map (zero network cost)
    rxiv_doi_map: dict[str, tuple[list[str], str]] = {}
    if RXIV_CACHE_JSONL.exists():
        for ln in RXIV_CACHE_JSONL.read_text(errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            pdoi = r.get("published_doi") or ""
            if pdoi:
                urls = build_rxiv_early_urls(r["server"], r["preprint_doi"], r["preprint_date"])
                if urls:
                    rxiv_doi_map[pdoi] = (urls, r.get("abstract") or "")

    # 2. Load existing Unpaywall cache
    upw_cache: dict[str, list[str]] = {}
    if UNPAYWALL_CACHE_JSONL.exists():
        for ln in UNPAYWALL_CACHE_JSONL.read_text(errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                upw_cache[r["doi"]] = r.get("pdfs") or []
            except Exception:
                pass
    log_msg(f"[Unpaywall] Loaded upw_cache={len(upw_cache)}, rxiv_doi_map={len(rxiv_doi_map)}")

    # 3. Gather Crossref items across requested groups (use cached cr_*.json, fetch only if missing)
    MEGA_BROAD_PREFILTER = {
        "Nature", "Science", "Cell", "Nature Communications", "Science Advances",
        "PNAS", "Optica", "Light: Science & Applications", "Nature Photonics",
    }
    IOP_VENUES = {"Journal of Neural Engineering", "Physics in Medicine & Biology"}
    all_items: list[dict[str, Any]] = []
    seen_cr_dois: set[str] = set()

    for g in groups:
        if g not in GROUP_SPECS:
            continue
        for venue, issn, _ht in GROUP_SPECS[g]["venues"]:
            v_items = fetch_crossref_for_venue(venue, issn, rows_per_year=850)
            for it in v_items:
                doi = it["doi"]
                if not doi or doi in seen_cr_dois or doi in enqueued_dois:
                    continue
                nt = core.norm_title(it["title"])
                if nt in enqueued_titles:
                    continue
                blob = it["title"] + " " + it.get("abstract", "")
                if venue in MEGA_BROAD_PREFILTER:
                    if not core.BME_BROAD_FILTER_RE.search(blob):
                        continue
                # For CMAME, allow both general BME and cardiopulmonary/biomechanics gap terms
                if venue == "CMAME":
                    if not (core.BME_BROAD_FILTER_RE.search(blob) or GAP_THEMES_RE.search(blob)):
                        continue
                seen_cr_dois.add(doi)
                gap_hit = bool(GAP_THEMES_RE.search(blob))
                it_copy = dict(it)
                it_copy["group"] = g
                it_copy["gap_hit"] = gap_hit
                all_items.append(it_copy)

    # Prioritize: 1) Gap themes (T06_CPS, T10_TDST, T08_BSWS) across E, C, D, A, B first!
    # 2) Non-gap items in E (Biomechanics/Cardiopulmonary/Robotics), D (TBME/TNSRE/JBHI), C (MedPhys/PMB/BOE), B (Tier1 Broad)
    g_rank = {g: i for i, g in enumerate(groups)}
    def item_sort_key(it: dict[str, Any]) -> tuple[int, int, int, str]:
        g = it["group"]
        v = it["venue"]
        is_target_venue = v in (
            "CMAME", "Biomechanics and Modeling in Mechanobiology", "Journal of Biomechanics",
            "Annals of Biomedical Engineering", "IEEE T-RO", "IJRR", "IEEE TMRB",
            "Medical Physics", "Physics in Medicine & Biology", "Biomedical Optics Express",
            "IEEE TBME", "IEEE TNSRE", "IEEE JBHI", "Journal of Neural Engineering", "npj Digital Medicine",
            "Nature Biomedical Engineering", "Science Robotics", "Science Translational Medicine",
            "Nature Communications", "Science Advances", "PNAS",
        )
        return (
            0 if it["gap_hit"] else 1,
            0 if is_target_venue else 1,
            g_rank.get(g, 99),
            it["doi"],
        )

    all_items.sort(key=item_sort_key)
    gap_total = sum(1 for x in all_items if x["gap_hit"])
    log_msg(f"[Unpaywall] Total candidate Crossref DOIs={len(all_items)} (gap_theme_hits={gap_total})")

    # Limit Unpaywall lookups cleanly to our budget (e.g. top 3,500 highest-priority DOIs -> ~5 min on 12 threads!)
    target_items = all_items[:max_upw_lookups] if max_upw_lookups > 0 else all_items
    need_upw = [it["doi"] for it in target_items if it["doi"] not in upw_cache]
    log_msg(f"[Unpaywall] Resolving {len(need_upw)} uncached DOIs on {unpaywall_threads} threads (out of {len(target_items)} prioritized)...")

    upw_lock = threading.Lock()
    upw_done = [0]
    upw_hits = [0]

    def fetch_one_upw(doi: str) -> tuple[str, list[str]]:
        u = f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi)}?email=bmebench@example.org"
        pdfs: list[str] = []
        for attempt in range(2):
            try:
                req = urllib.request.Request(u, headers=core.OA_HEADERS)
                with urllib.request.urlopen(req, timeout=14) as r:
                    d = json.loads(r.read().decode("utf-8", errors="ignore"))
                pdfs = extract_unpaywall_pdf_urls(d)
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    break
                if e.code == 429 and attempt == 0:
                    time.sleep(2.0)
                    continue
                break
            except Exception:
                if attempt == 0:
                    time.sleep(0.5)
                    continue
                break
        return doi, pdfs

    if need_upw:
        t_upw = time.time()
        new_entries: list[tuple[str, list[str]]] = []
        with ThreadPoolExecutor(max_workers=unpaywall_threads) as ex:
            futs = [ex.submit(fetch_one_upw, doi) for doi in need_upw]
            for f in as_completed(futs):
                doi, pdfs = f.result()
                upw_cache[doi] = pdfs
                new_entries.append((doi, pdfs))
                upw_done[0] += 1
                if pdfs:
                    upw_hits[0] += 1
                if upw_done[0] % 400 == 0 or upw_done[0] == len(need_upw):
                    log_msg(
                        f"[Unpaywall] resolved={upw_done[0]}/{len(need_upw)} "
                        f"with_pdf={upw_hits[0]} dt={time.time()-t_upw:.1f}s"
                    )
        with UNPAYWALL_CACHE_JSONL.open("a") as fp:
            for doi, pdfs in new_entries:
                fp.write(json.dumps({"doi": doi, "pdfs": pdfs}) + "\n")

    # 4. Build final verified queue prioritizing arXiv/institutional PDFs first, then IOP/rxiv
    final_cands: list[dict[str, Any]] = []
    for it in target_items:
        doi = it["doi"]
        venue = it["venue"]
        g = it["group"]
        pdf_urls = list(upw_cache.get(doi) or [])

        # Supplement from local RxivPubs cache (early CDN URLs + abstract)
        abstract = it.get("abstract") or ""
        if doi in rxiv_doi_map:
            r_urls, r_abs = rxiv_doi_map[doi]
            if not abstract and r_abs:
                abstract = r_abs
            for ru in r_urls:
                if ru not in pdf_urls:
                    pdf_urls.append(ru)

        # Supplement IOP OA CC articles if no faster URL yet
        if venue in IOP_VENUES and it.get("is_cc_oa") and not pdf_urls:
            pdf_urls.append(f"https://iopscience.iop.org/article/{doi}/pdf")

        # Skip bioRxiv/medRxiv if we have plenty of faster arXiv/institutional PDFs? Keep fast ones first!
        # Filter out bioRxiv/medRxiv when an arXiv or institutional URL exists
        non_rxiv = [u for u in pdf_urls if "biorxiv.org" not in u and "medrxiv.org" not in u]
        if non_rxiv:
            pdf_urls = non_rxiv
        if not pdf_urls:
            continue

        cand = make_candidate_from_fields(
            group_key=g,
            title=it["title"],
            venue=venue,
            pub_year=it["pub_year"],
            doi=doi,
            abstract=abstract,
            pdf_urls=pdf_urls,
            source_tag="unpaywall",
            uid=doi,
            global_seen_titles=enqueued_titles,
            global_seen_dois=enqueued_dois,
            stats=stats,
        )
        if cand:
            cand["gap_hit"] = it["gap_hit"]
            final_cands.append(cand)

    # Sort: fast non-rxiv & non-IOP first (arXiv + institutional repos!), gap_hit first, then IOP, then rxiv!
    def cand_sort_key(c: dict[str, Any]) -> tuple[int, int, int, str]:
        u0 = c["pdf_urls"][0]
        if "arxiv.org" in u0:
            lane_r = 0
        elif "biorxiv.org" not in u0 and "medrxiv.org" not in u0 and "iopscience.iop.org" not in u0:
            lane_r = 1
        elif "iopscience.iop.org" in u0:
            lane_r = 2
        else:
            lane_r = 3
        return (lane_r, 0 if c.get("gap_hit") else 1, -c["prio"], c["uid"])

    final_cands.sort(key=cand_sort_key)
    for g in groups:
        gc = [c for c in final_cands if c["group"] == g]
        group_counts[g] = {
            "queued": len(gc),
            "gap_hits": sum(1 for c in gc if c.get("gap_hit")),
            "arxiv_or_inst": sum(1 for c in gc if "biorxiv.org" not in c["pdf_urls"][0] and "medrxiv.org" not in c["pdf_urls"][0] and "iopscience.iop.org" not in c["pdf_urls"][0]),
            "y2025": sum(1 for c in gc if c["pub_year"] == 2025),
            "y2026": sum(1 for c in gc if c["pub_year"] == 2026),
        }
    stats["queued_total"] = len(final_cands)
    log_msg(f"[Unpaywall Queue] total={len(final_cands)} | per_group={group_counts}")

    if not final_cands:
        write_cumulative_summary(stats, budget_state, group_counts, pass1_totals, start_ts, status="completed")
        return

    work_q: queue.Queue[dict[str, Any]] = queue.Queue()
    for c in final_cands:
        work_q.put(c)

    iop_lock = threading.Lock()
    iop_last_t = [0.0]
    hw_lock = threading.Lock()
    hw_last_t = [0.0]
    state_lock = threading.Lock()
    stop_ev = threading.Event()

    def worker_u(tid: int) -> None:
        while not stop_ev.is_set():
            if deadline_ts and time.time() >= deadline_ts:
                stop_ev.set()
                break
            try:
                cand = work_q.get_nowait()
            except queue.Empty:
                break

            slug = core.make_slug(cand["venue"], cand["pub_year"], cand["title"])
            if (core.PREFETCH_ROOT / slug).exists():
                with state_lock:
                    stats["skip_existing_pdir"] += 1
                    stats["processed"] += 1
                continue

            chosen_url = cand["pdf_urls"][0]
            h = urllib.parse.urlparse(chosen_url).netloc.lower()
            if "iopscience.iop.org" in h:
                with iop_lock:
                    wait = (iop_last_t[0] + 1.2) - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                    iop_last_t[0] = time.monotonic()
            elif "biorxiv.org" in h or "medrxiv.org" in h:
                with hw_lock:
                    wait = (hw_last_t[0] + 2.5) - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                    hw_last_t[0] = time.monotonic()

            cand_for_core = {
                "title": cand["title"],
                "venue": cand["venue"],
                "pub_year": cand["pub_year"],
                "pdf_url": chosen_url,
                "doi": cand["doi"],
                "abstract": cand["abstract"],
                "hint_repos": cand["hint_repos"],
                "hint_theme": cand["hint_theme"],
            }
            src_channel = f"openalex_t1_t2:unpaywall:group_{cand['group']}"
            rec = core.verify_and_store_seed(
                cand_for_core,
                source_channel=src_channel,
                local_seen_repos=local_seen_repos,
                local_seen_titles=verify_seen_titles,
                min_pages=5,
            )

            with state_lock:
                stats["processed"] += 1
                if rec is not None:
                    stats["pdf_ok"] += 1
                    stats["verified_this_pass"] += 1
                    vnum = stats["verified_this_pass"]
                    if vnum <= 25 or vnum % 15 == 0:
                        log_msg(
                            f"[UPW VERIFIED #{vnum}] [{cand['group']}|gap={int(cand.get('gap_hit', False))}] "
                            f"{rec['venue']} ({rec['pub_year']}) repo={rec['repo_url']} code={rec['n_code_files']} | {rec['title'][:68]}"
                        )
                if stats["processed"] % 100 == 0:
                    log_msg(
                        f"[UPW Progress] processed={stats['processed']}/{stats['queued_total']} "
                        f"verified_upw={stats['verified_this_pass']} q_left={work_q.qsize()}"
                    )
                    write_cumulative_summary(stats, budget_state, group_counts, pass1_totals, start_ts, status="running")

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(worker_u, i) for i in range(max_workers)]
        for f in futs:
            f.result()

    write_cumulative_summary(stats, budget_state, group_counts, pass1_totals, start_ts, status="completed")
    log_msg(
        f"=== DONE Unpaywall Pass: processed={stats['processed']}, verified_upw={stats['verified_this_pass']}, "
        f"elapsed={time.time()-start_ts:.1f}s ==="
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAlex + RxivPubs Tier 1-2 BME Harvester")
    parser.add_argument("--groups", default="C,D,E,A,F,B", help="Comma-separated group priority order")
    parser.add_argument("--max-workers", type=int, default=16, help="Concurrent download/verify threads")
    parser.add_argument("--max-pages-default", type=int, default=20, help="Max OpenAlex pages per group")
    parser.add_argument("--max-pages-b", type=int, default=30, help="Max OpenAlex pages for Group B")
    parser.add_argument("--min-budget-usd", type=float, default=0.0005, help="OpenAlex remaining USD floor")
    parser.add_argument("--skip-oa-live", action="store_true", help="Skip live OpenAlex API calls (use cached pages only)")
    parser.add_argument("--no-rxiv-pubs", action="store_true", help="Disable bioRxiv/medRxiv published-articles supplement")
    parser.add_argument("--curated-rxiv", action="store_true", help="Use curated balanced high-yield queue for bioRxiv/medRxiv")
    parser.add_argument("--crossref-s2", action="store_true", help="Run zero-OpenAlex-budget Crossref ISSN + S2 batch fast-lane harvest")
    parser.add_argument("--unpaywall", action="store_true", help="Run 12-thread Unpaywall + RxivPubs gap-targeted harvest (zero S2 429s!)")
    parser.add_argument("--unpaywall-threads", type=int, default=12, help="Concurrent Unpaywall lookup threads")
    parser.add_argument("--max-upw-lookups", type=int, default=3200, help="Max prioritized Crossref DOIs to resolve via Unpaywall")
    parser.add_argument("--max-per-group", type=int, default=0, help="Optional cap on fast-lane candidates per group in --crossref-s2")
    parser.add_argument("--time-budget-min", type=float, default=0.0, help="Graceful stop after N minutes (0=no limit)")
    parser.add_argument("--min-rxiv-interval", type=float, default=1.85, help="Minimum seconds between HighWire CDN fetches")
    parser.add_argument("--fetch-only", action="store_true", help="Only fetch/cache metadata and print stats")
    args = parser.parse_args()

    core.LOGS_DIR.mkdir(parents=True, exist_ok=True)
    core.SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    core.PREFETCH_ROOT.mkdir(parents=True, exist_ok=True)

    start_ts = time.time()
    deadline_ts = (start_ts + args.time_budget_min * 60.0) if args.time_budget_min > 0 else 0.0
    groups = [g.strip().upper() for g in args.groups.split(",") if g.strip()]
    if args.unpaywall:
        log_msg(
            f"=== Starting worker_openalex_t1_t2 --unpaywall groups={groups} workers={args.max_workers} "
            f"upw_threads={args.unpaywall_threads} max_upw={args.max_upw_lookups} time_budget_min={args.time_budget_min} ==="
        )
        run_unpaywall_harvest(
            groups, args.max_workers, args.unpaywall_threads, args.max_upw_lookups, args.time_budget_min, start_ts
        )
        return
    if args.crossref_s2:
        log_msg(f"=== Starting worker_openalex_t1_t2 --crossref-s2 groups={groups} workers={args.max_workers} max_per_group={args.max_per_group} time_budget_min={args.time_budget_min} ===")
        run_crossref_s2_fast_harvest(groups, args.max_workers, args.time_budget_min, start_ts, max_per_group=args.max_per_group)
        return
    pass1_totals = load_pass1_totals()
    log_msg(
        f"=== Starting worker_openalex_t1_t2 groups={groups} workers={args.max_workers} "
        f"curated_rxiv={args.curated_rxiv} time_budget_min={args.time_budget_min} ==="
    )

    local_seen_repos, existing_titles, existing_dois = core.load_dedup_state()
    log_msg(f"Loaded VERIFIED_SEEDS dedup state: repos={len(local_seen_repos)}, titles={len(existing_titles)}, dois={len(existing_dois)}")

    enqueued_titles: set[str] = set(existing_titles)
    enqueued_dois: set[str] = set(existing_dois)
    verify_seen_titles: set[str] = set(existing_titles)

    stats: dict[str, Any] = {
        "raw_oa_works": 0,
        "raw_rxiv_pubs": 0,
        "queued_total": 0,
        "processed": 0,
        "pdf_ok": 0,
        "pdf_fail": 0,
        "verified_this_pass": 0,
        "skip_year": 0,
        "skip_type": 0,
        "skip_unmapped_venue": 0,
        "skip_title": 0,
        "skip_dedup": 0,
        "skip_broad_non_bme": 0,
        "skip_no_pdf_url": 0,
        "skip_existing_pdir": 0,
        "dl_fail_reasons": Counter(),
    }
    budget_state: dict[str, Any] = {"api_calls": 0, "remaining_usd": None, "exhausted": bool(args.skip_oa_live)}

    fast_list: list[dict[str, Any]] = []
    rxiv_list: list[dict[str, Any]] = []

    for g in groups:
        if g not in GROUP_SPECS:
            continue
        mp = args.max_pages_b if g == "B" else args.max_pages_default
        works = load_openalex_group_works(
            g, max_pages=mp, min_budget_usd=args.min_budget_usd,
            budget_state=budget_state, skip_live=args.skip_oa_live,
        )
        for w in works:
            stats["raw_oa_works"] += 1
            wtype = (w.get("type") or "").lower()
            if wtype in NON_RESEARCH_TYPES:
                stats["skip_type"] += 1
                continue
            venue = map_canonical_venue(w)
            cand = make_candidate_from_fields(
                group_key=g,
                title=html.unescape(str(w.get("title") or "")).strip(),
                venue=venue,
                pub_year=int(w.get("publication_year") or 0),
                doi=normalize_doi(w.get("doi")),
                abstract=reconstruct_abstract(w.get("abstract_inverted_index")),
                pdf_urls=extract_ranked_pdf_urls(w),
                source_tag="openalex",
                uid=(w.get("id") or "").rsplit("/", 1)[-1],
                global_seen_titles=enqueued_titles,
                global_seen_dois=enqueued_dois,
                stats=stats,
            )
            if not cand:
                continue
            if classify_lane(cand["pdf_url"]) == "fast":
                fast_list.append(cand)
            else:
                rxiv_list.append(cand)

    if not args.no_rxiv_pubs:
        rxiv_recs = fetch_rxiv_pubs_supplement()
        for r in rxiv_recs:
            stats["raw_rxiv_pubs"] += 1
            g = r["group"]
            if g not in groups:
                continue
            pdf_urls = build_rxiv_early_urls(r["server"], r["preprint_doi"], r["preprint_date"])
            cand = make_candidate_from_fields(
                group_key=g,
                title=r["title"],
                venue=r["venue"],
                pub_year=int(r["pub_year"]),
                doi=r["published_doi"],
                abstract=r["abstract"],
                pdf_urls=pdf_urls,
                source_tag=f"rxiv_pubs_{r['server']}",
                uid=r["preprint_doi"],
                global_seen_titles=enqueued_titles,
                global_seen_dois=enqueued_dois,
                stats=stats,
            )
            if cand:
                rxiv_list.append(cand)

    if args.curated_rxiv:
        # In curated Pass 2 mode, skip fast_list already drained in Pass 1 unless new
        rxiv_ordered = build_curated_rxiv_queue(rxiv_list)
        fast_ordered: list[dict[str, Any]] = []
    else:
        g_order = {g: i for i, g in enumerate(groups)}
        fast_ordered = sorted(fast_list, key=lambda c: (g_order.get(c["group"], 99), -c["prio"], c["uid"]))
        rxiv_ordered = build_curated_rxiv_queue(rxiv_list)

    work_q: queue.Queue[dict[str, Any]] = queue.Queue()
    for c in fast_ordered:
        work_q.put(c)
    for c in rxiv_ordered:
        work_q.put(c)

    all_queued = fast_ordered + rxiv_ordered
    group_counts: dict[str, dict[str, int]] = {}
    for g in groups:
        gc = [c for c in all_queued if c["group"] == g]
        group_counts[g] = {
            "queued": len(gc),
            "y2025": sum(1 for c in gc if c["pub_year"] == 2025),
            "y2026": sum(1 for c in gc if c["pub_year"] == 2026),
            "abs_has_gh": sum(1 for c in gc if c["has_gh"]),
            "abs_has_kw": sum(1 for c in gc if c["has_code_kw"]),
        }
    stats["queued_total"] = len(all_queued)
    log_msg(f"[Total Queued This Pass] total={len(all_queued)} (fast={len(fast_ordered)}, rxiv={len(rxiv_ordered)})")
    for g, d in group_counts.items():
        log_msg(f"  Group {g}: {d}")

    if args.fetch_only:
        write_cumulative_summary(stats, budget_state, group_counts, pass1_totals, start_ts, status="fetch_only")
        return

    hw_gate = HighWireGate(min_interval=args.min_rxiv_interval, max_interval=6.5)
    state_lock = threading.Lock()
    stop_event = threading.Event()

    def process_one(cand: dict[str, Any]) -> None:
        slug = core.make_slug(cand["venue"], cand["pub_year"], cand["title"])
        if (core.PREFETCH_ROOT / slug).exists():
            with state_lock:
                stats["skip_existing_pdir"] += 1
                stats["processed"] += 1
            return

        chosen_url = cand["pdf_urls"][0]
        if "biorxiv.org" in chosen_url or "medrxiv.org" in chosen_url:
            with hw_gate._fetch_lock:
                wait = (hw_gate._last_end + hw_gate.interval) - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                hw_gate._last_end = time.monotonic()

        cand_for_core = {
            "title": cand["title"],
            "venue": cand["venue"],
            "pub_year": cand["pub_year"],
            "pdf_url": chosen_url,
            "doi": cand["doi"],
            "abstract": cand["abstract"],
            "hint_repos": cand["hint_repos"],
            "hint_theme": cand["hint_theme"],
        }
        src_channel = f"openalex_t1_t2:{cand['source_tag']}:group_{cand['group']}"
        rec = core.verify_and_store_seed(
            cand_for_core,
            source_channel=src_channel,
            local_seen_repos=local_seen_repos,
            local_seen_titles=verify_seen_titles,
            min_pages=5,
        )

        with state_lock:
            stats["processed"] += 1
            if rec is not None:
                stats["verified_this_pass"] += 1
                vnum = stats["verified_this_pass"]
                if vnum <= 20 or vnum % 15 == 0:
                    log_msg(
                        f"[PASS2 VERIFIED #{vnum}] [{cand['group']}|{cand['source_tag']}] "
                        f"{rec['venue']} ({rec['pub_year']}) repo={rec['repo_url']} code={rec['n_code_files']} | {rec['title'][:70]}"
                    )
            proc = stats["processed"]
            if proc % 50 == 0:
                log_msg(
                    f"[Pass2 Progress] processed={proc}/{stats['queued_total']} pdf_ok={stats['pdf_ok']} "
                    f"pdf_fail={stats['pdf_fail']} verified_pass2={stats['verified_this_pass']} "
                    f"(q_left={work_q.qsize()} hw_int={hw_gate.interval:.2f}s hw_429={hw_gate.n_429})"
                )
                write_cumulative_summary(stats, budget_state, group_counts, pass1_totals, start_ts, status="running")

    def worker_loop(tid: int) -> None:
        while not stop_event.is_set():
            if deadline_ts and time.time() >= deadline_ts:
                stop_event.set()
                break
            try:
                cand = work_q.get_nowait()
            except queue.Empty:
                break
            process_one(cand)

    try:
        with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
            futs = [ex.submit(worker_loop, i) for i in range(args.max_workers)]
            for f in futs:
                f.result()
    except KeyboardInterrupt:
        stop_event.set()
        log_msg("Interrupted! Flushing cumulative summary...")
        write_cumulative_summary(stats, budget_state, group_counts, pass1_totals, start_ts, status="interrupted")
        raise

    write_cumulative_summary(stats, budget_state, group_counts, pass1_totals, start_ts, status="completed")
    log_msg(
        f"=== DONE worker_openalex_t1_t2: pass2_processed={stats['processed']}, "
        f"pass2_verified={stats['verified_this_pass']}, elapsed={time.time()-start_ts:.1f}s ==="
    )


if __name__ == "__main__":
    main()
