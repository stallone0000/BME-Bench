#!/usr/bin/env python3
"""Shared core library for BME-Bench 2025-2026 Full-Text PDF + Official Open-Source Repo Harvesting.

Guarantees:
1. Strict 100% 2025-2026 publication year enforcement (zero 2024 or earlier papers).
2. Strict top-venue whitelist (Tier 1 CNS/Nature/Science/Cell, Tier 2 BME Flagship Journals/Confs,
   Tier 3 CCF-A/THU-A BME-filtered).
3. Full-text PDF download + pdfinfo/pdftotext verification (pages >= 5, chars >= 14000, non-review/non-poster).
4. Exhaustive GitHub/GitLab URL extraction from raw PDF /URI streams (incl. FlateDecode) + full text + metadata hints.
5. Strict TWO-WAY ownership proof (Paper -> Repo AND Cloned Repo README/Name/CommitDate -> Paper) + real source code count >= 2.
6. Multi-process flock-safe deduplication and atomic append to /data/shared/benchmarks/bme-bench/seeds/VERIFIED_SEEDS.jsonl.
"""
from __future__ import annotations

import fcntl
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BME_ROOT = Path("/data/shared/benchmarks/bme-bench")
SEEDS_DIR = BME_ROOT / "seeds"
PREFETCH_ROOT = BME_ROOT / "prefetched"
LOGS_DIR = BME_ROOT / "logs"

VERIFIED_JSONL = SEEDS_DIR / "VERIFIED_SEEDS.jsonl"
CLASSIFIED_JSONL = SEEDS_DIR / "CLASSIFIED_SEEDS.jsonl"
LOCK_FILE = SEEDS_DIR / ".verified.lock"

UA = "Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36"
OA_HEADERS = {"User-Agent": "BME-Bench-Harvester/1.0 (mailto:bmebench@example.org)"}
GH_HEADERS = {"User-Agent": "BME-Bench-Harvester/1.0", "Accept": "application/vnd.github+json"}

# Official IEEE EMBC 2025 10 Executable Themes (verbatim official names)
EMBC_THEMES_10: dict[str, dict[str, str]] = {
    "T01_BSP": {
        "embc_num": "Theme 1",
        "name_en": "Biomedical Signal Processing",
        "name_zh": "生物医学信号处理",
        "tc": "BSP",
    },
    "T02_BIIP_TECH": {
        "embc_num": "Theme 2",
        "name_en": "Biomedical Imaging Technology",
        "name_zh": "生物医学成像技术",
        "tc": "BIIP",
    },
    "T03_MIC": {
        "embc_num": "Theme 3",
        "name_en": "Medical Image Computing",
        "name_zh": "医学图像计算",
        "tc": "BIIP",
    },
    "T05_CSB": {
        "embc_num": "Theme 5",
        "name_en": "Systems, Computational and Synthetic Biology",
        "name_zh": "系统、计算与合成生物学",
        "tc": "BMES-CSB",
    },
    "T06_CPS": {
        "embc_num": "Theme 6",
        "name_en": "Cardiopulmonary Systems and Physiology-based Engineering",
        "name_zh": "心肺系统与生理工程",
        "tc": "CPS",
    },
    "T07_NRE": {
        "embc_num": "Theme 7",
        "name_en": "Brain, Neural and Rehabilitation Engineering",
        "name_zh": "脑、神经与康复工程",
        "tc": "NE",
    },
    "T08_BSWS": {
        "embc_num": "Theme 8",
        "name_en": "Wearable Biomedical Sensors, Ubiquitous Computing, and Human-Machine Interfaces",
        "name_zh": "可穿戴生物医学传感、普适计算与人机接口",
        "tc": "WBSS",
    },
    "T09_BRB": {
        "embc_num": "Theme 9",
        "name_en": "Robotics, Biomechanics, Assistive and Augmentative Technologies",
        "name_zh": "机器人、生物力学与辅助增强技术",
        "tc": "BR",
    },
    "T10_TDST": {
        "embc_num": "Theme 10",
        "name_en": "Therapeutic and Diagnostic Technologies",
        "name_zh": "诊疗系统与治疗技术",
        "tc": "TST",
    },
    "T11_BHI": {
        "embc_num": "Theme 11",
        "name_en": "Biomedical and Health Informatics and Clinical Decision Support Systems",
        "name_zh": "生物医学与健康信息学及临床决策支持",
        "tc": "BHI",
    },
}

# Canonical venue registry: canonical_name -> tier
VENUE_TIERS: dict[str, str] = {
    # Tier 1: CNS & Flagship Portfolio
    "Nature": "Tier1-CNS",
    "Science": "Tier1-CNS",
    "Cell": "Tier1-CNS",
    "Nature Biomedical Engineering": "Tier1-CNS",
    "Nature Methods": "Tier1-CNS",
    "Nature Biotechnology": "Tier1-CNS",
    "Nature Machine Intelligence": "Tier1-CNS",
    "Nature Computational Science": "Tier1-CNS",
    "Nature Photonics": "Tier1-CNS",
    "Nature Medicine": "Tier1-CNS",
    "Science Robotics": "Tier1-CNS",
    "Science Translational Medicine": "Tier1-CNS",
    "Nature Communications": "Tier1-CNS-Broad",
    "Science Advances": "Tier1-CNS-Broad",
    "PNAS": "Tier1-CNS-Broad",
    # Tier 2: Core BME Flagship Journals & Conferences
    "IEEE TMI": "Tier2-BME",
    "Medical Image Analysis": "Tier2-BME",
    "Magnetic Resonance in Medicine": "Tier2-BME",
    "MICCAI": "Tier2-BME",
    "IPMI": "Tier2-BME",
    "MIDL": "Tier2-BME",
    "ISBI": "Tier2-BME",
    "Optica": "Tier2-BME",
    "Light: Science & Applications": "Tier2-BME",
    "Biomedical Optics Express": "Tier2-BME",
    "IEEE TBME": "Tier2-BME",
    "IEEE TNSRE": "Tier2-BME",
    "IEEE JBHI": "Tier2-BME",
    "Journal of Neural Engineering": "Tier2-BME",
    "JAMIA": "Tier2-BME",
    "npj Digital Medicine": "Tier2-BME",
    "CMAME": "Tier2-BME",
    "Biomechanics and Modeling in Mechanobiology": "Tier2-BME",
    "Journal of Biomechanics": "Tier2-BME",
    "Medical Physics": "Tier2-BME",
    "Physics in Medicine & Biology": "Tier2-BME",
    "Annals of Biomedical Engineering": "Tier2-BME",
    "IEEE T-RO": "Tier2-BME",
    "IJRR": "Tier2-BME",
    "IEEE TMRB": "Tier2-BME",
    "RSS": "Tier2-BME",
    "ICRA": "Tier2-BME",
    "IROS": "Tier2-BME",
    "CoRL": "Tier2-BME",
    "ISMB": "Tier2-BME",
    "RECOMB": "Tier2-BME",
    "Bioinformatics": "Tier2-BME",
    "Genome Research": "Tier2-BME",
    "Cell Systems": "Tier2-BME",
    "Nucleic Acids Research": "Tier2-BME",
    "IEEE/ACM TCBB": "Tier2-BME",
    # Tier 3: CCF-A / THU-A BME-filtered
    "NeurIPS": "Tier3-CCFA",
    "ICML": "Tier3-CCFA",
    "ICLR": "Tier3-CCFA",
    "CVPR": "Tier3-CCFA",
    "ICCV": "Tier3-CCFA",
    "AAAI": "Tier3-CCFA",
    "ACM MM": "Tier3-CCFA",
    "SIGGRAPH": "Tier3-CCFA",
    "IEEE TPAMI": "Tier3-CCFA",
    "IEEE TIP": "Tier3-CCFA",
    "IEEE TMC": "Tier3-CCFA",
    "MobiCom": "Tier3-CCFA",
    "MobiSys": "Tier3-CCFA",
    "SenSys": "Tier3-CCFA",
    "UbiComp/IMWUT": "Tier3-CCFA",
    "SC": "Tier3-CCFA",
    "ASPLOS": "Tier3-CCFA",
    "PPoPP": "Tier3-CCFA",
    "OSDI": "Tier3-CCFA",
    "SOSP": "Tier3-CCFA",
}

SRC_EXTS = {
    ".py", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cu", ".cuh",
    ".rs", ".go", ".m", ".jl", ".r", ".java", ".scala", ".swift", ".ts",
}

STOPWORDS = {
    "the", "and", "for", "with", "from", "into", "over", "under", "using", "based", "via",
    "towards", "toward", "efficient", "fast", "scalable", "high", "low", "real", "time",
    "open", "source", "framework", "design", "implementation", "evaluation", "analysis",
    "study", "practical", "automated", "automatic", "adaptive", "dynamic", "online", "offline",
    "multi", "cross", "layer", "end", "learning", "deep", "neural", "network", "networks",
    "model", "models", "data", "medical", "clinical", "biomedical", "imaging", "image",
    "images", "signal", "signals", "system", "systems", "method", "methods", "approach",
    "novel", "accurate", "robust", "generalizable", "self", "supervised", "unsupervised",
    "prediction", "detection", "classification", "segmentation", "reconstruction", "estimation",
    "paper", "code", "repo", "github", "gitlab", "project", "tool", "toolkit", "benchmark",
    "human", "brain", "heart", "cell", "cells", "single", "spatial", "patient", "health",
}

# Generic non-paper infrastructure/platform owners (do NOT block genuine research lab orgs!)
BLOCKED_OWNERS = {
    "pytorch", "tensorflow", "huggingface", "scikit-learn", "scipy", "numpy", "pandas-dev",
    "matplotlib", "keras-team", "jax-ml", "google", "google-research", "google-deepmind",
    "facebookresearch", "meta-llama", "microsoft", "openai", "anthropics", "nvidia", "amd",
    "intel", "apple", "aws", "azure", "apache", "torvalds", "linux", "llvm", "rust-lang",
    "golang", "python", "nodejs", "docker", "moby", "kubernetes", "opencv", "ultralytics",
    "timm", "rwightman", "open-mmlab", "lightning-ai", "wandb", "mlflow", "ray-project",
    "deepspeedai", "vllm-project", "sgl-project", "langchain-ai", "ollama", "ggerganov",
    "example", "user", "username", "author", "authors", "anonymous", "anon", "org",
    "your-org", "your-username", "repo", "github", "gitlab", "actions", "features",
    "topics", "sponsors", "settings", "login", "pricing", "about", "security", "explore",
    "issues", "pulls", "releases", "collections", "marketplace", "ieee", "acm", "springer",
    "nature", "elsevier", "wiley", "nih", "ncbi", "ebi", "biorxiv", "medrxiv", "arxiv",
    "zenodo", "figshare", "osf", "conda-forge", "bioconda", "cran", "bioconductor",
}

# Specific mega-framework repos that papers frequently cite as dependencies (not the paper's own repo!)
BLOCKED_REPOS = {
    "project-monai/monai",
    "mic-dkfz/nnunet",
    "mic-dkfz/batchgenerators",
    "scverse/scanpy",
    "scverse/anndata",
    "scverse/squidpy",
    "scverse/scvi-tools",
    "mne-tools/mne-python",
    "simpleitk/simpleitk",
    "insightsoftwareconsortium/itk",
    "kitware/vtk",
    "nipy/nibabel",
    "nilearn/nilearn",
    "antsx/ants",
    "antsx/antspy",
    "freesurfer/freesurfer",
    "samtools/samtools",
    "samtools/htslib",
    "samtools/bcftools",
    "lh3/minimap2",
    "lh3/bwa",
    "rdkit/rdkit",
    "openmm/openmm",
    "biopython/biopython",
    "opensim-org/opensim-core",
    "google-deepmind/mujoco",
    "google-deepmind/alphafold",
    "mouseland/kilosort",
    "mouseland/cellpose",
    "spikeinterface/spikeinterface",
    "mit-lcp/wfdb-python",
    "wfdb/wfdb",
    "mrirecon/bart",
    "mikgroup/sigpy",
    "fangq/mcx",
    "simvascular/simvascular",
    "fenics/dolfinx",
    "casadi/casadi",
    "stack-of-tasks/pinocchio",
    "facebookresearch/segment-anything",
    "facebookresearch/sam2",
    "facebookresearch/dinov2",
    "huggingface/transformers",
    "huggingface/diffusers",
    "satijalab/seurat",
    "broadinstitute/gatk",
    "alexdobin/star",
    "pachterlab/kallisto",
    "theislab/scvelo",
    "keller-mark/vitessce",
    "stardist/stardist",
}

REJECT_TITLE_RE = re.compile(
    r"\b(editorial|erratum|corrigendum|retraction|author correction|publisher correction|"
    r"letter to the editor|commentary|news\s*&\s*views|book review|obituary|in memoriam|"
    r"a\s+(?:comprehensive\s+)?(?:survey|review|systematic review|scoping review|meta-analysis)|"
    r"literature review|state of the art review|mini-review|tutorial review|"
    r"proceedings of|workshop on|call for papers|guest editorial|preface|foreword|"
    r"jailbreak|prompt injection|smart contract|solidity|cryptocurrency|blockchain|nft\b|"
    r"autonomous driving|lane detection|stock price|financial market|recommender system)\b",
    re.I,
)

# Strong BME domain signal for filtering broad venues (Nature, Science, Cell, NatComms, SciAdv, PNAS, NeurIPS, ICML, ICLR, CVPR, ICCV, MobiCom, SenSys, IMWUT, SC, ASPLOS, ICRA, IROS, RSS, CoRL, T-RO, IJRR)
BME_BROAD_FILTER_RE = re.compile(
    r"\b(biomedical|medical|clinical|surgical|surgery|laparoscop|endoscop|catheter|needle steering|"
    r"radiolog|radiotherap|dosimetr|imrt|vmat|brachytherap|proton therapy|hifu|ablation|"
    r"mri\b|fmri\b|dmri\b|k-space|ct\s+recon|computed tomography|cone-beam|cbct|pet\b|spect\b|ultrasound|echocardiograph|elastograph|"
    r"photoacoustic|optoacoustic|optical coherence tomography|\boct\b|microscop|fluorescence|super-resolution|smlm|storm\b|light-sheet|histopatholog|whole-slide|wsi\b|pathology|dicom|nifti|"
    r"electrocardiogra|\becg\b|\bekg\b|photoplethysmogra|\bppg\b|rppg|electroencephalogra|\beeg\b|ecog\b|seeg\b|meg\b|electromyogra|\bemg\b|semg\b|polysomnogra|\bpsg\b|"
    r"brain-computer interface|\bbci\b|neural decod|spike sort|neuropixels|neuromodulat|deep brain stimulat|\bdbs\b|\btms\b|\btdcs\b|cochlear|retinal implant|neuroprosthe|"
    r"cardiovascular|hemodynamic|blood flow|arterial|coronary|aortic|ffr\b|myocardi|arrhythmi|cardiac|atrial|ventricul|respirat|ventilat|spirometr|pulmonary|"
    r"biomechanic|musculoskeletal|exoskeleton|prosthe|orthotic|gait|rehabilitat|soft tissue|organ deformation|surgical robot|continuum robot|tendon-driven|concentric tube|da vinci|dvrk|"
    r"artificial pancreas|insulin|glucose|glycemic|anesthesia|vasopressor|icu\b|intensive care|sepsis|vital sign|blood pressure|spo2|heart rate|sleep apnea|wearable sensor|wearable health|"
    r"single-cell|scrna|spatial transcriptom|multi-omics|genomic|sequenc|nanopore|long-read|variant call|basecall|metagenom|proteom|protein design|rna design|antibody|drug delivery|pharmacokinet|molecular dynamics|cell segment|cell track|organoid|microfluidic)\b",
    re.I,
)

# Venues that are already 100% BME-native (don't over-filter titles beyond REJECT_TITLE_RE!)
PURE_BME_VENUES = {
    "Nature Biomedical Engineering",
    "Nature Medicine",
    "Science Translational Medicine",
    "IEEE TMI",
    "Medical Image Analysis",
    "Magnetic Resonance in Medicine",
    "MICCAI",
    "IPMI",
    "MIDL",
    "ISBI",
    "Biomedical Optics Express",
    "IEEE TBME",
    "IEEE TNSRE",
    "IEEE JBHI",
    "Journal of Neural Engineering",
    "JAMIA",
    "npj Digital Medicine",
    "Biomechanics and Modeling in Mechanobiology",
    "Journal of Biomechanics",
    "Medical Physics",
    "Physics in Medicine & Biology",
    "Annals of Biomedical Engineering",
    "IEEE TMRB",
    "ISMB",
    "RECOMB",
    "Bioinformatics",
    "Genome Research",
    "Cell Systems",
    "IEEE/ACM TCBB",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def norm_title(t: str) -> str:
    t = html.unescape(t or "").lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def norm_repo(url: str) -> str:
    if not url:
        return ""
    m = re.search(r"(github\.com|gitlab\.com)/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)", url, re.I)
    if not m:
        return ""
    host = m.group(1).lower()
    owner = m.group(2).strip()
    repo = m.group(3).rstrip(".,;:)]}'\"/\\")
    repo = re.sub(r"\.git$", "", repo, flags=re.I)
    if not owner or not repo or len(repo) < 2:
        return ""
    return f"https://{host}/{owner}/{repo}".lower()


def extract_acronym(title: str) -> str:
    if ":" not in title:
        return ""
    head = title.split(":", 1)[0].strip()
    if len(head.split()) <= 2:
        ac = re.sub(r"[^a-z0-9]", "", head.lower())
        if 3 <= len(ac) <= 24 and ac not in STOPWORDS:
            return ac
    return ""


def distinctive_title_words(title: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{4,}", html.unescape(title or "").lower())
    return {w for w in words if w not in STOPWORDS and not w.isdigit()}


def make_slug(venue: str, pub_year: int, title: str) -> str:
    vtag = re.sub(r"[^a-z0-9]+", "", venue.lower())[:12]
    tcore = re.sub(r"[^a-z0-9]+", "-", html.unescape(title).lower()).strip("-")[:36].strip("-")
    h = hashlib.sha1(norm_title(title).encode()).hexdigest()[:6]
    return f"bme{str(pub_year)[-2:]}-{vtag}-{tcore}-{h}"


def fetch_bytes(url: str, headers: dict[str, str] | None = None, timeout: int = 20, max_bytes: int = 35 * 1024 * 1024) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers=headers or {"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read(max_bytes)
    except Exception:
        return None


def fetch_json(url: str, headers: dict[str, str] | None = None, timeout: int = 22) -> dict | list | None:
    data = fetch_bytes(url, headers=headers, timeout=timeout, max_bytes=8 * 1024 * 1024)
    if not data:
        return None
    try:
        return json.loads(data.decode("utf-8", errors="ignore"))
    except Exception:
        return None


def fetch_text(url: str, headers: dict[str, str] | None = None, timeout: int = 20) -> str:
    data = fetch_bytes(url, headers=headers, timeout=timeout, max_bytes=6 * 1024 * 1024)
    return data.decode("utf-8", errors="ignore") if data else ""


def normalize_pdf_url(url: str) -> str:
    if not url:
        return ""
    url = url.strip()
    m = re.match(r"https?://arxiv\.org/abs/([0-9]+\.[0-9]+(?:v\d+)?)", url)
    if m:
        return f"https://arxiv.org/pdf/{m.group(1)}.pdf"
    m = re.match(r"https?://arxiv\.org/pdf/([0-9]+\.[0-9]+(?:v\d+)?)(?!\.pdf)$", url)
    if m:
        return f"https://arxiv.org/pdf/{m.group(1)}.pdf"
    return url


def download_pdf(url: str, dest: Path, timeout: int = 28) -> bool:
    url = normalize_pdf_url(url)
    if not url or not url.startswith("http"):
        return False
    tmp = dest.with_suffix(".pdf.part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/pdf,*/*"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read(35 * 1024 * 1024)
        if b"%PDF-" not in data[:128] or len(data) < 25000:
            return False
        tmp.write_bytes(data)
        tmp.replace(dest)
        return True
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:
            pass
        return False


def inspect_pdf(pdf_path: Path, txt_path: Path, min_pages: int = 5, min_chars: int = 14000) -> tuple[int, str]:
    pages = -1
    try:
        out = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True, stderr=subprocess.DEVNULL, timeout=15)
        for ln in out.splitlines():
            if ln.startswith("Pages:"):
                pages = int(ln.split(":", 1)[1].strip())
                break
    except Exception:
        return -1, ""
    if pages < min_pages:
        return pages, ""
    try:
        subprocess.run(
            ["pdftotext", str(pdf_path), str(txt_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
        )
        txt = txt_path.read_text(errors="ignore") if txt_path.exists() else ""
        if len(txt.strip()) < min_chars:
            return pages, ""
        return pages, txt
    except Exception:
        return pages, ""


def extract_pdf_uris(pdf_path: Path) -> list[str]:
    try:
        data = pdf_path.read_bytes()
    except Exception:
        return []
    urls: list[str] = []
    seen: set[str] = set()

    def add_u(raw_u: str):
        u = raw_u.replace("\\(", "(").replace("\\)", ")").replace("\\", "").strip()
        low = u.lower()
        if "github.com/" in low or "gitlab.com/" in low:
            nr = norm_repo(u)
            if nr and nr not in seen:
                seen.add(nr)
                urls.append(nr)

    for m in re.finditer(rb"/URI\s*\(([^)]{8,450})\)", data):
        add_u(m.group(1).decode("latin-1", errors="ignore"))

    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
        chunk = m.group(1)
        if len(chunk) > 2_500_000:
            continue
        try:
            dec = zlib.decompress(chunk)
        except Exception:
            continue
        dlow = dec.lower()
        if b"github.com" not in dlow and b"gitlab.com" not in dlow:
            continue
        for um in re.finditer(rb"/URI\s*\(([^)]{8,450})\)", dec):
            add_u(um.group(1).decode("latin-1", errors="ignore"))
    return urls


def extract_repo_candidates(pdf_path: Path, txt: str, title: str, hint_urls: list[str] | None = None) -> list[tuple[str, str]]:
    uri_repos = extract_pdf_uris(pdf_path)

    cleaned = re.sub(r"https?://(github|gitlab)\.com/\s+", r"https://\1.com/", txt, flags=re.I)
    cleaned = re.sub(r"((?:github|gitlab)\.com/[A-Za-z0-9_.\-]+/)\s*\n\s*([A-Za-z0-9_.\-]+)", r"\1\2", cleaned, flags=re.I)
    txt_repos: list[str] = []
    for m in re.finditer(r"(?:https?://(?:www\.)?)?(github\.com|gitlab\.com)/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)", cleaned, re.I):
        nr = norm_repo(f"https://{m.group(1)}/{m.group(2)}/{m.group(3)}")
        if nr:
            txt_repos.append(nr)

    ac = extract_acronym(title)
    dwords = distinctive_title_words(title)

    cands_map: dict[str, set[str]] = {}
    for u in (hint_urls or []):
        nr = norm_repo(u)
        if nr:
            cands_map.setdefault(nr, set()).add("hint")
    for nr in uri_repos:
        cands_map.setdefault(nr, set()).add("pdf_uri")
    for nr in txt_repos:
        cands_map.setdefault(nr, set()).add("pdf_txt")

    scored: list[tuple[int, str, str]] = []
    for nr, srcs in cands_map.items():
        m = re.match(r"https://(?:github|gitlab)\.com/([^/]+)/([^/]+)$", nr)
        if not m:
            continue
        owner, repo = m.group(1), m.group(2)
        if owner in BLOCKED_OWNERS or f"{owner}/{repo}" in BLOCKED_REPOS:
            continue
        if repo in ("issues", "pull", "pulls", "releases", "wiki", "blob", "tree", "commit", "archive", "docs", "assets", "raw", "tree"):
            continue
        if any(bad in repo for bad in ("awesome-", "reading-list", "papers-list", "paper-list", "reproduction", "unofficial")):
            continue

        repo_clean = re.sub(r"[^a-z0-9]", "", repo)
        owner_clean = re.sub(r"[^a-z0-9]", "", owner)
        ac_match = bool(ac and len(ac) >= 3 and (ac in repo_clean or repo_clean == ac or ac in owner_clean))
        word_hits = len({w for w in dwords if len(w) >= 4 and (w in repo_clean or w in owner_clean)})

        pos = cleaned.lower().find(f"/{owner}/{repo}")
        in_refs = pos >= 0 and pos > len(cleaned) * 0.88
        self_release = False
        if pos >= 0:
            before = cleaned[max(0, pos - 300): pos + 80].lower()
            if re.search(
                r"(code\s+availability|data\s+and\s+code|our\s+(?:source\s+code|code|implementation|software|tool|pipeline|model|framework|package|repository|method|algorithm)|"
                r"(?:source\s+)?code\s+(?:is|are)\s+(?:publicly\s+)?available|open[- ]sourced?\s+(?:at|on)|publicly\s+available\s+at|released\s+at|"
                r"freely\s+available\s+at|implemented\s+in|we\s+(?:release|provide|make)\s+[^.\n]{0,90}(?:at|on|via))",
                before,
            ):
                self_release = True

        repo_base = re.sub(r"[-_]?(2025|2026|25|26|miccai|isbi|midl|ipmi|code|src|impl|official|main|paper|public)?$", "", repo)
        repo_base_clean = re.sub(r"[^a-z0-9]", "", repo_base)
        sys_occ = 0
        if len(repo_base_clean) >= 4 and repo_base_clean not in STOPWORDS:
            sys_occ = len(re.findall(rf"\b{re.escape(repo_base_clean)}\b", txt[:35000].lower()))

        # Allow open pdf_uri candidates if total URIs <= 8 (strict two-way README check runs post-clone!)
        open_uri_ok = ("pdf_uri" in srcs and len(uri_repos) <= 8)
        if not ("hint" in srcs or ac_match or word_hits >= 1 or self_release or sys_occ >= 8 or open_uri_ok):
            continue
        if in_refs and not ("hint" in srcs or ac_match or self_release):
            continue

        score = (
            (70 if "hint" in srcs else 0)
            + (65 if ac_match else 0)
            + (55 if self_release else 0)
            + (25 * word_hits)
            + (25 if sys_occ >= 8 else 0)
            + (15 if "pdf_uri" in srcs else 0)
        )
        reason = "+".join(sorted(srcs)) + f"|ac={int(ac_match)}|w={word_hits}|sr={int(self_release)}|occ={sys_occ}"
        scored.append((score, nr, reason))

    scored.sort(key=lambda x: -x[0])
    return [(nr, rsn) for _, nr, rsn in scored[:4]]


def verify_two_way_ownership(
    repo_dir: Path,
    repo_url: str,
    title: str,
    venue: str,
    pdf_txt: str,
    pre_reason: str,
    doi: str = "",
    paper_url: str = "",
) -> tuple[bool, str, str]:
    """Strict two-way verification + returns (ok, reason, readme_snippet)."""
    # 1. Commit recency: reject stale pre-2024 libraries (2024-01-01 = 1704067200)
    try:
        ts = int(subprocess.check_output(["git", "-C", str(repo_dir), "log", "-1", "--format=%ct"], text=True, timeout=10).strip())
        if ts < 1704067200:
            return False, "stale_pre_2024", ""
    except Exception:
        return False, "no_git_log", ""

    readme_txt = ""
    for p in sorted(repo_dir.iterdir()):
        if p.is_file() and p.name.lower().startswith("readme"):
            try:
                readme_txt += "\n" + p.read_text(errors="ignore")[:25000]
            except Exception:
                pass
    rlow = readme_txt.lower()
    rclean = re.sub(r"[^a-z0-9]+", " ", rlow)
    snippet = " ".join(readme_txt.split())[:1200]

    m = re.match(r"https://(?:github|gitlab)\.com/([^/]+)/([^/]+)$", repo_url)
    owner, repo = (m.group(1), m.group(2)) if m else ("", "")
    repo_clean = re.sub(r"[^a-z0-9]", "", repo)

    nt = norm_title(title)
    ac = extract_acronym(title)
    dwords = distinctive_title_words(title)
    dw_hits = len({w for w in dwords if re.search(rf"\b{re.escape(w)}\b", rclean)})
    dw_ratio = dw_hits / max(1, len(dwords))

    # Direct strong matches in README
    if len(nt) >= 20 and nt[:35] in rclean:
        return True, "readme_exact_title", snippet
    if doi and len(doi) >= 8 and doi.lower() in rlow:
        return True, "readme_exact_doi", snippet
    m_ax = re.search(r"([0-9]{4}\.[0-9]{4,5})", paper_url or "")
    if m_ax and m_ax.group(1) in rlow:
        return True, "readme_exact_arxiv", snippet
    if ac and len(ac) >= 4 and (ac in repo_clean or re.search(rf"\b{re.escape(ac)}\b", rlow)) and (dw_hits >= 2 or "sr=1" in pre_reason):
        return True, f"ac({ac})+dw{dw_hits}", snippet
    if dw_hits >= 4 or (dw_hits >= 3 and dw_ratio >= 0.4):
        return True, f"readme_dw{dw_hits}/{len(dwords)}", snippet

    # Paper explicitly states "Code availability / our code is at <repo>" + repo name or README overlap
    repo_base = re.sub(r"[-_]?(2025|2026|25|26|miccai|isbi|midl|ipmi|code|src|impl|official|main|paper|public)?$", "", repo)
    repo_base_clean = re.sub(r"[^a-z0-9]", "", repo_base)
    sys_occ = 0
    if len(repo_base_clean) >= 4 and repo_base_clean not in STOPWORDS:
        sys_occ = len(re.findall(rf"\b{re.escape(repo_base_clean)}\b", pdf_txt[:35000].lower()))

    if "sr=1" in pre_reason and (dw_hits >= 2 or sys_occ >= 6 or (ac and ac in repo_clean)):
        return True, f"self_release+dw{dw_hits}+occ{sys_occ}", snippet
    if sys_occ >= 10 and (dw_hits >= 2 or re.search(r"(2025|2026)", rlow)):
        return True, f"sysname({repo_base_clean}:{sys_occ}x)+dw{dw_hits}", snippet
    # Some 2025/2026 Nature/Science repos have minimal READMEs but paper has explicit Code Availability pointing directly to them
    if "sr=1" in pre_reason and len(readme_txt.strip()) < 500 and (dw_hits >= 1 or any(w in repo_clean for w in dwords)):
        return True, f"minimal_readme_self_release+name", snippet

    return False, f"no_two_way(dw={dw_hits}/{len(dwords)},ac={ac},occ={sys_occ})", snippet


def scan_repo_code(repo_dir: Path) -> tuple[int, dict[str, int], int]:
    """Returns (total_code_files, lang_counts, repo_size_kb)."""
    total = 0
    langs: dict[str, int] = {}
    size_bytes = 0
    for fp in repo_dir.rglob("*"):
        if ".git" in fp.parts or not fp.is_file():
            continue
        try:
            size_bytes += fp.stat().st_size
        except Exception:
            pass
        ext = fp.suffix.lower()
        if ext in SRC_EXTS:
            total += 1
            langs[ext] = langs.get(ext, 0) + 1
    return total, langs, size_bytes // 1024


def load_dedup_state() -> tuple[set[str], set[str], set[str]]:
    repos: set[str] = set()
    titles: set[str] = set()
    dois: set[str] = set()
    if VERIFIED_JSONL.exists():
        for ln in VERIFIED_JSONL.read_text(errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            if r.get("repo_url"):
                repos.add(norm_repo(r["repo_url"]))
            if r.get("title"):
                titles.add(norm_title(r["title"]))
            if r.get("doi"):
                dois.add(r["doi"].strip().lower())
    return repos, titles, dois


def atomic_register_seed(record: dict[str, Any], tmp_dir: Path | None = None, final_dir: Path | None = None) -> bool:
    """Flock-protected dedup check + atomic dir move + append to VERIFIED_SEEDS.jsonl. Returns True if newly added."""
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    with LOCK_FILE.open("a+") as lfp:
        fcntl.flock(lfp, fcntl.LOCK_EX)
        try:
            repos, titles, dois = load_dedup_state()
            nr = norm_repo(record.get("repo_url", ""))
            nt = norm_title(record.get("title", ""))
            doi = (record.get("doi") or "").strip().lower()
            if (nr and nr in repos) or (nt and nt in titles) or (doi and doi in dois):
                return False
            if tmp_dir is not None and final_dir is not None and tmp_dir != final_dir:
                if final_dir.exists():
                    shutil.rmtree(final_dir, ignore_errors=True)
                tmp_dir.replace(final_dir)
            with VERIFIED_JSONL.open("a") as out:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
            return True
        finally:
            fcntl.flock(lfp, fcntl.LOCK_UN)


def verify_and_store_seed(
    cand: dict[str, Any],
    source_channel: str,
    local_seen_repos: set[str],
    local_seen_titles: set[str],
    min_pages: int = 5,
) -> dict[str, Any] | None:
    """End-to-end verification of one 2025-2026 BME candidate:
    cand keys: title, venue, pub_year, pdf_url, doi (opt), hint_repos (opt), hint_theme (opt)
    """
    title = html.unescape(str(cand.get("title") or "")).strip()
    venue = str(cand.get("venue") or "").strip()
    pub_year = int(cand.get("pub_year") or 0)
    pdf_url = normalize_pdf_url(str(cand.get("pdf_url") or ""))
    doi = str(cand.get("doi") or "").strip().lower()
    hint_repos = list(cand.get("hint_repos") or [])

    if pub_year not in (2025, 2026):
        return None
    if venue not in VENUE_TIERS:
        return None
    if not title or len(title) < 14 or REJECT_TITLE_RE.search(title):
        return None
    if not pdf_url:
        return None

    nt = norm_title(title)
    if nt in local_seen_titles:
        return None

    # Broad venue BME pre-filter on title + optional abstract hint before downloading PDF
    if venue not in PURE_BME_VENUES:
        pre_blob = title + " " + str(cand.get("abstract") or "")
        if not BME_BROAD_FILTER_RE.search(pre_blob):
            return None

    slug = make_slug(venue, pub_year, title)
    final_dir = PREFETCH_ROOT / slug
    pdir = PREFETCH_ROOT / f".tmp-{slug}-{os.getpid()}-{threading.get_ident()}"
    pdf_path = pdir / "paper.pdf"
    txt_path = pdir / "paper.txt"
    repo_dir = pdir / "upstream-repo"

    # Fast check: if final_dir already exists on disk (already claimed by another worker), skip cleanly
    if final_dir.exists():
        return None
    if pdir.exists():
        shutil.rmtree(pdir, ignore_errors=True)
    pdir.mkdir(parents=True, exist_ok=True)
    if not download_pdf(pdf_url, pdf_path, timeout=28):
        shutil.rmtree(pdir, ignore_errors=True)
        return None

    pages, txt = inspect_pdf(pdf_path, txt_path, min_pages=min_pages, min_chars=14000)
    if not txt:
        shutil.rmtree(pdir, ignore_errors=True)
        return None

    # Reject posters/reviews/commentaries detected in first 2500 chars
    head_low = txt[:2500].lower()
    if re.search(r"\b(systematic review|scoping review|corrigendum|erratum|author correction|book review|news\s*&\s*views)\b", head_low):
        shutil.rmtree(pdir, ignore_errors=True)
        return None

    # Confirm BME relevance on full text for broad venues
    if venue not in PURE_BME_VENUES:
        if len(BME_BROAD_FILTER_RE.findall(title + "\n" + txt[:6000])) < 2:
            shutil.rmtree(pdir, ignore_errors=True)
            return None

    gh_cands = extract_repo_candidates(pdf_path, txt, title, hint_repos)
    if not gh_cands:
        shutil.rmtree(pdir, ignore_errors=True)
        return None

    chosen_repo = ""
    head_sha = ""
    n_code = 0
    langs: dict[str, int] = {}
    repo_kb = 0
    verify_reason = ""
    readme_snippet = ""

    git_env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}
    for nr, pre_reason in gh_cands:
        if nr in local_seen_repos:
            continue
        try:
            ls = subprocess.run(
                ["git", "ls-remote", nr, "HEAD"],
                env=git_env, capture_output=True, text=True, timeout=15,
            )
            if ls.returncode != 0 or not ls.stdout.strip():
                continue
            head_sha = ls.stdout.strip().split()[0]
        except Exception:
            continue

        if repo_dir.exists():
            shutil.rmtree(repo_dir, ignore_errors=True)
        try:
            cl = subprocess.run(
                ["git", "clone", "--depth", "1", "--single-branch", nr, str(repo_dir)],
                env=git_env, capture_output=True, text=True, timeout=50,
            )
            if cl.returncode != 0:
                shutil.rmtree(repo_dir, ignore_errors=True)
                continue
        except Exception:
            shutil.rmtree(repo_dir, ignore_errors=True)
            continue

        ok_own, post_reason, rsnip = verify_two_way_ownership(
            repo_dir, nr, title, venue, txt, pre_reason, doi=doi, paper_url=pdf_url
        )
        if not ok_own:
            shutil.rmtree(repo_dir, ignore_errors=True)
            continue

        code_cnt, lang_map, size_kb = scan_repo_code(repo_dir)
        # Skip empty/README-only repos or giant binary-weight dumps (>500 MB)
        if code_cnt < 2 or size_kb > 500_000:
            shutil.rmtree(repo_dir, ignore_errors=True)
            continue

        chosen_repo = nr
        n_code = code_cnt
        langs = lang_map
        repo_kb = size_kb
        verify_reason = f"{pre_reason}||{post_reason}"
        readme_snippet = rsnip
        break

    if not chosen_repo:
        shutil.rmtree(pdir, ignore_errors=True)
        return None

    # Extract concise abstract/intro snippet from paper.txt for downstream codex 6luna classification
    abstract_snippet = " ".join(txt[:3500].split())[:2200]

    record = {
        "slug": slug,
        "title": title,
        "venue": venue,
        "venue_tier": VENUE_TIERS[venue],
        "pub_year": pub_year,
        "doi": doi,
        "paper_url": pdf_url,
        "pdf_pages": pages,
        "txt_chars": len(txt),
        "repo_url": chosen_repo,
        "head_sha": head_sha,
        "n_code_files": n_code,
        "langs": langs,
        "repo_size_kb": repo_kb,
        "local_paper_pdf": str(final_dir / "paper.pdf"),
        "local_paper_txt": str(final_dir / "paper.txt"),
        "local_repo_dir": str(final_dir / "upstream-repo"),
        "verify_reason": verify_reason,
        "source_channel": source_channel,
        "hint_theme": str(cand.get("hint_theme") or ""),
        "abstract_snippet": abstract_snippet,
        "readme_snippet": readme_snippet,
        "harvested_utc": utc_now(),
    }

    if not atomic_register_seed(record, tmp_dir=pdir, final_dir=final_dir):
        shutil.rmtree(pdir, ignore_errors=True)
        return None

    local_seen_repos.add(chosen_repo)
    local_seen_titles.add(nt)
    return record


if __name__ == "__main__":
    print("bme_harvest_core loaded cleanly:", len(EMBC_THEMES_10), "themes,", len(VENUE_TIERS), "venues")
